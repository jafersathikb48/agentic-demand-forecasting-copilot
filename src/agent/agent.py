"""Agent providers: a rule-based offline router and an Anthropic tool-calling adapter.

The offline router matches keywords and ids in the question to pick one tool, calls it on
the real data and renders a templated answer from its output. It is used when no
ANTHROPIC_API_KEY is set and as the fallback when the LLM answer fails the guardrail.
"""
import json
import logging
import os
import re
from typing import Any

from src.agent.guardrails import ungrounded_numbers
from src.agent.tools import Toolbox

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-sonnet-5-5"
MAX_TOOL_ROUNDS = 5


def _has(q: str, *words: str) -> bool:
    """True if any word (or word prefix ending in *) appears as a whole word in q."""
    return any(re.search(rf"\b{w[:-1]}\w*" if w.endswith("*") else rf"\b{w}\b", q)
               for w in words)


STORE = re.compile(r"\b(?:ca|tx|wi)_\d+\b")
PRODUCT = re.compile(r"\b(?:foods|hobbies|household)_\d+_\d{3}\b")
SEGMENT = re.compile(r"\b(?:(?:ca|tx|wi)_\d+|ca|tx|wi|foods|hobbies|household)\b")


def route(question: str, store: str = "CA_1",
          product: str = "FOODS_3_090") -> tuple[str, dict[str, Any]]:
    """Pick a tool and its arguments; store and product are used when the question names none."""
    q = question.lower()
    found_store, found_product = STORE.search(q), PRODUCT.search(q)
    s = found_store.group().upper() if found_store else store
    p = found_product.group().upper() if found_product else product
    if "lead time" in q or "service level" in q or _has(q, "simulat*"):
        lead = 14 if _has(q, "doubl*") else 7
        return "simulate_policy", {"store": s, "product": p, "lead": lead}
    if _has(q, "reorder*", "order", "orders", "ordering", "replenish*", "restock*"):
        return "recommend_reorders", {"store": s}
    if _has(q, "model", "models", "compar*", "accura*", "wape"):
        seg = SEGMENT.search(PRODUCT.sub(" ", q))
        return "compare_models", {"segment": seg.group().upper() if seg else "all"}
    if _has(q, "why", "explain*"):
        return "explain_forecast", {"store": s, "product": p}
    return "get_forecast", {"store": s, "product": p, "horizon": 7}


def render(tool: str, r: dict[str, Any]) -> str:
    if tool == "get_forecast":
        return (f"{r['product']} at {r['store']}: {r['total_units']} units over {r['days']} days "
                f"(daily mean {r['daily_mean']}, interval {r['daily_lower_mean']} to "
                f"{r['daily_upper_mean']}).")
    if tool == "explain_forecast":
        change = "no recent sales" if r["change_pct"] is None else f"{r['change_pct']}%"
        return (f"{r['product']} at {r['store']}: forecast daily mean {r['forecast_daily_mean']} "
                f"vs recent {r['recent_daily_mean']} ({change}). Price "
                f"{r['price_next']} vs {r['price_recent']}; price-reduction days recent "
                f"{r['discount_days_recent']} and ahead {r['discount_days_ahead']}; "
                f"calendar event days ahead {r['event_days_ahead']}. "
                "These are associations, not causal effects.")
    if tool == "compare_models":
        scores = "; ".join(f"{m} WAPE {v['wape']}" for m, v in r["scores"].items())
        return f"Segment {r['segment']}: {scores}. Best: {r['best_model']}."
    if tool == "simulate_policy":
        return (f"{r['product']} at {r['store']} with lead time {r['lead_days']} days: stockout "
                f"rate {r['stockout_rate_pct']}%, fill rate {r['fill_rate_pct']}%, holding cost "
                f"{r['holding_cost']}.")
    items = "; ".join(f"{i['product']} reorder at {i['reorder_point']}, order "
                      f"{i['order_quantity']}" for i in r["items"])
    return f"Reorders for {r['store']}: {items}."


def call_tool(box: Toolbox, name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Run one of the registered tools; any other attribute name is rejected."""
    if name not in TOOL_NAMES:
        raise ValueError(f"unknown tool: {name}")
    clean = {k: str(v) if k in ID_ARGS else v for k, v in args.items()}
    return getattr(box, name)(**clean)


def ask_offline(question: str, box: Toolbox) -> dict[str, Any]:
    """Answer with the rule-based router: one tool call and a templated answer."""
    tool, args = route(question, *box.default_series())
    try:
        result = call_tool(box, tool, args)
    except (ValueError, TypeError) as err:
        return {"answer": str(err), "tool": tool, "outputs": []}
    return {"answer": render(tool, result), "tool": tool, "outputs": [result]}


def _schema(name: str, props: dict[str, str], required: list[str]) -> dict[str, Any]:
    return {"name": name, "description": name.replace("_", " "),
            "input_schema": {"type": "object", "required": required,
                             "properties": {k: {"type": v} for k, v in props.items()}}}


SP = {"store": "string", "product": "string"}
SCHEMAS: list[Any] = [
    _schema("get_forecast", {**SP, "horizon": "integer"}, ["store", "product"]),
    _schema("compare_models", {"segment": "string"}, []),
    _schema("explain_forecast", SP, ["store", "product"]),
    _schema("simulate_policy", {**SP, "lead": "number", "lead_std": "number",
                                "service": "number"}, ["store", "product"]),
    _schema("recommend_reorders", {"store": "string"}, ["store"]),
]
TOOL_NAMES = frozenset(schema["name"] for schema in SCHEMAS)
ID_ARGS = frozenset({"store", "product", "segment"})


def ask_anthropic(question: str, box: Toolbox) -> dict[str, Any]:
    import anthropic

    client = anthropic.Anthropic()
    messages: list[Any] = [{"role": "user", "content": question}]
    outputs: list[dict] = []
    system = ("Answer using the tools only. State only numbers exactly as tools return them. "
              "Store ids look like CA_1, product ids like FOODS_3_090, categories like FOODS "
              "and regions (states) like CA.")
    for _ in range(MAX_TOOL_ROUNDS):
        try:
            reply = client.messages.create(
                model=os.getenv("ANTHROPIC_MODEL") or DEFAULT_MODEL, max_tokens=1024,
                system=system, tools=SCHEMAS, messages=messages)
        except anthropic.APIError as err:
            logger.warning("Anthropic request failed, using the offline answer: %s", err)
            break
        if reply.stop_reason != "tool_use":
            text = "".join(b.text for b in reply.content if b.type == "text")
            if not outputs or ungrounded_numbers(text, outputs):
                break  # guardrail: fall back to the offline router's answer
            return {"answer": text, "tool": "llm", "outputs": outputs}
        results = []
        for block in reply.content:
            if block.type != "tool_use":
                continue
            try:
                out = call_tool(box, block.name, block.input)
                outputs.append(out)
                failed = False
            except (ValueError, TypeError) as err:
                out, failed = {"error": str(err)}, True
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": json.dumps(out), "is_error": failed})
        messages += [{"role": "assistant", "content": reply.content},
                     {"role": "user", "content": results}]
    return ask_offline(question, box)


def ask(question: str, box: Toolbox) -> dict[str, Any]:
    if os.getenv("ANTHROPIC_API_KEY"):
        return ask_anthropic(question, box)
    return ask_offline(question, box)
