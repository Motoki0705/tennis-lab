"""Light merge-gate authorization policy."""

from __future__ import annotations


def auto_merge(value: str | None) -> bool:
    if value not in {None, "0", "1"}:
        raise ValueError("AGENT_AUTO_MERGE must be unset, 0 or 1")
    return value == "1"
