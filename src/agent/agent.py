"""Providers: a deterministic offline mock and an Anthropic tool-calling adapter."""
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


def route(question: str) -> tuple[str, dict[str, Any]]:
    q = question.lower()
    store = re.search(r"\bs\d{2}\b", q)
    product = re.search(r"\bp\d{3}\b", q)
    s = store.group().upper() if store else "S00"
    p = product.group().upper() if product else "P000"
    if "lead time" in q or "simulate" in q or "service level" in q:
        lead = 14 if "double" in q else 7
        return "simulate_policy", {"store": s, "product": p, "lead": lead}
    if "reorder" in q or "order" in q:
        return "recommend_reorders", {"store": s}
    if "model" in q or "compare" in q or "accura" in q:
        seg = re.search(r"\b[scr]\d{1,2}\b", q)
        return "compare_models", {"segment": seg.group().upper() if seg else "all"}
    if "why" in q or "explain" in q:
        return "explain_forecast", {"store": s, "product": p}
    return "get_forecast", {"store": s, "product": p, "horizon": 7}


def render(tool: str, r: dict[str, Any]) -> str:
    if tool == "get_forecast":
        return (f"{r['product']} at {r['store']}: {r['total_units']} units over {r['days']} days "
                f"(daily mean {r['daily_mean']}, interval {r['daily_lower_mean']} to "
                f"{r['daily_upper_mean']}).")
    if tool == "explain_forecast":
        return (f"{r['product']} at {r['store']}: forecast daily mean {r['forecast_daily_mean']} "
                f"vs recent {r['recent_daily_mean']} ({r['change_pct']}%). Price "
                f"{r['price_next']} vs {r['price_recent']}; recent promo days "
                f"{r['promo_days_recent']}; holiday days ahead {r['holiday_days_ahead']}. "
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


def ask_mock(question: str, box: Toolbox) -> dict[str, Any]:
    tool, args = route(question)
    try:
        result = call_tool(box, tool, args)
    except ValueError as err:
        return {"answer": str(err), "tool": tool, "outputs": []}
    return {"answer": render(tool, result), "tool": tool, "outputs": [result]}


def _schema(name: str, props: dict[str, str], required: list[str]) -> dict[str, Any]:
    return {"name": name, "description": name.replace("_", " "),
            "input_schema": {"type": "object", "required": required,
                             "properties": {k: {"type": v} for k, v in props.items()}}}


SP = {"store": "string", "product": "string"}
SCHEMAS = [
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
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    outputs: list[dict] = []
    system = ("Answer using the tools only. State only numbers exactly as tools return them. "
              "Store ids look like S00, product ids like P000.")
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
                break  # guardrail: fall back to the deterministic answer
            return {"answer": text, "tool": "llm", "outputs": outputs}
        results = []
        for block in reply.content:
            if block.type != "tool_use":
                continue
            try:
                out = call_tool(box, block.name, block.input)
                outputs.append(out)
            except (ValueError, TypeError) as err:
                out = {"error": str(err)}
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": json.dumps(out)})
        messages += [{"role": "assistant", "content": reply.content},
                     {"role": "user", "content": results}]
    return ask_mock(question, box)


def ask(question: str, box: Toolbox) -> dict[str, Any]:
    if os.getenv("ANTHROPIC_API_KEY"):
        return ask_anthropic(question, box)
    return ask_mock(question, box)
