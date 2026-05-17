from __future__ import annotations

import re
from collections.abc import Iterable

NUMBER = r"[+-]?\d[\d,]*(?:\.\d+)?"


def search_number(patterns: Iterable[str], text: str) -> float | None:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE | re.DOTALL)
        if match:
            return float(match.group("value").replace(",", ""))
    return None


def search_int(patterns: Iterable[str], text: str) -> int | None:
    value = search_number(patterns, text)
    if value is None:
        return None
    return int(value)
