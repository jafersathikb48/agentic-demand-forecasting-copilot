from src.agent.guardrails import ungrounded_numbers


def test_guardrail_catches_invented_number() -> None:
    assert ungrounded_numbers("Sales will be 999 units", [{"total": 10}]) == ["999"]
