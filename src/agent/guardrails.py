"""An answer may only state numbers that appear in tool outputs."""
import re
from typing import Any

NUMBER = re.compile(r"(?<![A-Za-z0-9_.])-?\d+(?:\.\d+)?")


def _collect(obj: Any, out: list[float]) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _collect(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _collect(v, out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out.append(float(obj))


def ungrounded_numbers(answer: str, tool_outputs: list[dict]) -> list[str]:
    allowed: list[float] = []
    _collect(tool_outputs, allowed)
    text = re.sub(r"\d{4}-\d{2}-\d{2}", "", answer.replace(",", ""))
    return [n for n in NUMBER.findall(text)
            if not any(abs(abs(float(n)) - abs(a)) < 1e-6 for a in allowed)]
