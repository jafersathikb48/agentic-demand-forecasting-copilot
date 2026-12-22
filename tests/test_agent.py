import pandas as pd
import pytest
from conftest import load_sample, make_toolbox

from src.agent.agent import ask_offline, call_tool, route
from src.agent.guardrails import ungrounded_numbers
from src.agent.tools import Toolbox


@pytest.fixture(scope="module")
def box() -> Toolbox:
    return make_toolbox(load_sample())


@pytest.mark.parametrize("question,tool", [
    ("Why is the forecast for FOODS_3_090 at CA_1 high next week?", "explain_forecast"),
    ("What if lead time doubles for FOODS_3_090 at CA_1?", "simulate_policy"),
    ("What should I reorder at TX_1?", "recommend_reorders"),
    ("Compare models", "compare_models"),
    ("Compare models for HOBBIES", "compare_models"),
    ("Which model is most accurate in TX?", "compare_models"),
    ("Forecast HOUSEHOLD_1_110 at TX_1", "get_forecast"),
])
def test_routing_and_grounding(box: Toolbox, question: str, tool: str) -> None:
    assert route(question)[0] == tool
    reply = ask_offline(question, box)
    assert reply["outputs"], reply["answer"]
    assert ungrounded_numbers(reply["answer"], reply["outputs"]) == []


@pytest.mark.parametrize("question,tool,args", [
    ("Show the forecast near the border for FOODS_3_090", "get_forecast",
     {"store": "CA_1", "product": "FOODS_3_090", "horizon": 7}),
    ("Which model is most accurate in FOODS?", "compare_models", {"segment": "FOODS"}),
    ("Compare models at CA_1 for HOBBIES_1_348", "compare_models", {"segment": "CA_1"}),
    ("Should I restock TX_1?", "recommend_reorders", {"store": "TX_1"}),
    ("Simulate HOBBIES_1_348 at TX_1", "simulate_policy",
     {"store": "TX_1", "product": "HOBBIES_1_348", "lead": 7}),
])
def test_routing_matches_whole_words(question: str, tool: str, args: dict) -> None:
    assert route(question) == (tool, args)


def test_questions_without_ids_use_the_data(box: Toolbox) -> None:
    assert box.default_series() == ("CA_1", "FOODS_3_090")
    reply = ask_offline("What is the forecast for next week?", box)
    assert reply["outputs"][0]["store"] == "CA_1"


def test_guardrail_catches_invented_number() -> None:
    assert ungrounded_numbers("Sales will be 999 units", [{"total": 10}]) == ["999"]


def test_guardrail_accepts_grounded_text() -> None:
    outputs = [{"units": 1250, "bias": 3.5}]
    text = "FOODS_3_090 at CA_1 sold 1,250 units on 2016-01-05"
    assert ungrounded_numbers(text, outputs) == []
    assert ungrounded_numbers("Bias was -3.5", outputs) == []


def test_unknown_tool_is_rejected(box: Toolbox) -> None:
    for name in ("load", "_series", "history", "does_not_exist"):
        with pytest.raises(ValueError):
            call_tool(box, name, {})


def test_ids_are_case_insensitive(box: Toolbox) -> None:
    out = call_tool(box, "get_forecast", {"store": "ca_1", "product": "foods_3_090"})
    assert (out["store"], out["product"]) == ("CA_1", "FOODS_3_090")


def test_unknown_ids_are_rejected(box: Toolbox) -> None:
    reply = ask_offline("Forecast FOODS_9_999 at CA_1", box)
    assert reply["outputs"] == [] and "unknown" in reply["answer"]
    with pytest.raises(ValueError):
        box.compare_models("WI")


def test_simulation_rejects_invalid_inputs(box: Toolbox) -> None:
    with pytest.raises(ValueError):
        box.simulate_policy("CA_1", "FOODS_3_090", lead=0)
    with pytest.raises(ValueError):
        box.simulate_policy("CA_1", "FOODS_3_090", service=1.0)
    with pytest.raises(ValueError):
        box.recommend_reorders("WI_9")


def test_guardrail_ignores_booleans() -> None:
    assert ungrounded_numbers("It is 1 unit", [{"stub": True}]) == ["1"]


def test_explain_without_recent_sales(box: Toolbox) -> None:
    hist = box.history.copy()
    hist.loc[hist["product"] == "HOBBIES_1_348", "sales"] = 0
    quiet = Toolbox(hist, box.backtest, box.forecast)
    out = quiet.explain_forecast("CA_1", "HOBBIES_1_348")
    assert out["change_pct"] is None
    reply = ask_offline("Why is the forecast for HOBBIES_1_348 at CA_1 high?", quiet)
    assert "no recent sales" in reply["answer"]
    assert ungrounded_numbers(reply["answer"], reply["outputs"]) == []


def test_explain_reports_real_calendar_inputs(box: Toolbox) -> None:
    out = box.explain_forecast("CA_1", "FOODS_3_090")
    assert {"discount_days_recent", "discount_days_ahead", "event_days_ahead"} <= set(out)
    assert out["days_recent"] == 28 and isinstance(out["price_next"], float)
    assert pd.notna(out["recent_daily_mean"])
