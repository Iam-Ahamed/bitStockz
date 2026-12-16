"""Lightweight thread-safe counter for swallowed exceptions across background & IO paths."""

from __future__ import annotations

import threading
from collections import Counter
from typing import Dict

_LOCK = threading.Lock()
_COUNTS: Counter[str] = Counter()


def record_swallowed_error(scope: str, exc: BaseException) -> int:
    """Increment and return the swallowed-error count for ``scope:ExceptionType``."""
    key = f"{scope}:{type(exc).__name__}"
    with _LOCK:
        _COUNTS[key] += 1
        return int(_COUNTS[key])


def get_swallowed_error_counts() -> Dict[str, int]:
    """Return a snapshot of all swallowed-error counters."""
    with _LOCK:
        return dict(_COUNTS)


def reset_swallowed_error_counts() -> None:
    """Clear swallowed-error counters (tests)."""
    with _LOCK:
        _COUNTS.clear()
