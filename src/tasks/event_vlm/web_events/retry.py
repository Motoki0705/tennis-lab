"""Classify runner failures and keep automatic retry delays bounded."""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass
from typing import Any

_ACCOUNT_FAILURE = re.compile(
    r"\b(?:401|403|insufficient[_ ]quota|invalid[_ ]api[_ ]key|unauthorized)\b"
    r"|authentication|login required|purchase more credits|out of credits|"
    r"usage limit|weekly limit|billing|credit balance"
)
_TRANSIENT_FAILURE = re.compile(
    r"\b(?:408|429|500|502|503|504)\b|rate[_ ]limit|too many requests|"
    r"connection reset|connection refused|server overloaded|"
    r"service unavailable|temporarily unavailable|stream disconnected|"
    r"timed? out"
)


def _error_text(run: dict[str, Any]) -> str:
    return json.dumps(
        [
            run.get("error"),
            run.get("runtime", {}).get("runtime_errors"),
        ]
    ).lower()


def account_failure(run: dict[str, Any]) -> bool:
    return run.get("turn_end_reason") in {
        "usage_limit",
        "runtime_error",
        "cli_error",
    } and bool(_ACCOUNT_FAILURE.search(_error_text(run)))


def transient_failure(run: dict[str, Any]) -> bool:
    reason = run.get("turn_end_reason")
    if reason == "timeout":
        return True
    if reason not in {"usage_limit", "runtime_error", "cli_error"}:
        return False
    detail = _error_text(run)
    return not _ACCOUNT_FAILURE.search(detail) and bool(
        _TRANSIENT_FAILURE.search(detail)
    )


@dataclass(frozen=True)
class RetryPolicy:
    retries: int = 0
    initial_seconds: float = 30
    max_seconds: float = 240

    def __post_init__(self) -> None:
        if not 0 <= self.retries <= 20:
            raise ValueError("transient retries must be between 0 and 20")
        if not (
            0 < self.initial_seconds <= self.max_seconds
            and math.isfinite(self.max_seconds)
        ):
            raise ValueError(
                "backoff requires finite positive initial and maximum seconds"
            )

    def delay(self, attempt: int) -> float:
        base = min(self.max_seconds, self.initial_seconds * 2 ** (attempt - 1))
        return random.uniform(base / 2, base)
