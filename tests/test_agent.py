import pandas as pd
import pytest

from src.agent.agent import ask_mock, route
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


def test_guardrail_catches_invented_number() -> None:
    assert ungrounded_numbers("Sales will be 999 units", [{"total": 10}]) == ["999"]
