import pandas as pd
import pytest

from src.agent.agent import ask_mock, call_tool, route
from src.agent.guardrails import ungrounded_numbers
from src.agent.tools import Toolbox
from src.data.generate_synthetic import generate


@pytest.fixture(scope="module")
def box() -> Toolbox:
    hist = generate(1, 2, 300)
    back = hist.assign(seasonal_naive=hist["sales"] + 1, ets=hist["sales"] + 2,
                       lightgbm=hist["sales"] * 1.1)
    fc = hist[hist["date"] > hist["date"].max() - pd.Timedelta(days=28)]
    fc = fc.assign(forecast=5.0, lower=2.0, upper=9.0)
    return Toolbox(hist, back, fc)


@pytest.mark.parametrize("question,tool", [
    ("Why is the forecast for P001 at S00 high next week?", "explain_forecast"),
    ("What if lead time doubles for P001 at S00?", "simulate_policy"),
    ("What should I reorder at S00?", "recommend_reorders"),
    ("Compare models", "compare_models"),
    ("Forecast P001 at S00", "get_forecast"),
])
def test_routing_and_grounding(box: Toolbox, question: str, tool: str) -> None:
    assert route(question)[0] == tool
    reply = ask_mock(question, box)
    assert reply["outputs"]
    assert ungrounded_numbers(reply["answer"], reply["outputs"]) == []


@pytest.mark.parametrize("question,tool", [
    ("Show the forecast near the border for P001", "get_forecast"),
    ("Forecast P002 at S00 for the next week", "get_forecast"),
    ("Which model is most accurate in C3?", "compare_models"),
    ("Should I restock S00?", "recommend_reorders"),
    ("Simulate P001 at S00", "simulate_policy"),
])
def test_routing_matches_whole_words(question: str, tool: str) -> None:
    assert route(question)[0] == tool


def test_guardrail_catches_invented_number() -> None:
    assert ungrounded_numbers("Sales will be 999 units", [{"total": 10}]) == ["999"]


def test_guardrail_accepts_grounded_text() -> None:
    outputs = [{"units": 1250, "bias": 3.5}]
    assert ungrounded_numbers("P001 at S00 sold 1,250 units on 2026-01-05", outputs) == []
    assert ungrounded_numbers("Bias was -3.5", outputs) == []


def test_unknown_tool_is_rejected(box: Toolbox) -> None:
    for name in ("load", "_series", "history", "does_not_exist"):
        with pytest.raises(ValueError):
            call_tool(box, name, {})


def test_ids_are_case_insensitive(box: Toolbox) -> None:
    out = call_tool(box, "get_forecast", {"store": "s00", "product": "p001"})
    assert (out["store"], out["product"]) == ("S00", "P001")


def test_simulation_rejects_invalid_inputs(box: Toolbox) -> None:
    with pytest.raises(ValueError):
        box.simulate_policy("S00", "P001", lead=0)
    with pytest.raises(ValueError):
        box.simulate_policy("S00", "P001", service=1.0)
    with pytest.raises(ValueError):
        box.recommend_reorders("S99")


def test_guardrail_ignores_booleans() -> None:
    assert ungrounded_numbers("It is 1 unit", [{"stub": True}]) == ["1"]


def test_explain_without_recent_sales(box: Toolbox) -> None:
    hist = box.history.copy()
    hist.loc[hist["product"] == "P001", "sales"] = 0
    quiet = Toolbox(hist, box.backtest, box.forecast)
    out = quiet.explain_forecast("S00", "P001")
    assert out["change_pct"] is None
    reply = ask_mock("Why is the forecast for P001 at S00 high?", quiet)
    assert "no recent sales" in reply["answer"]
    assert ungrounded_numbers(reply["answer"], reply["outputs"]) == []
