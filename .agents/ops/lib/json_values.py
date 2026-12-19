"""Strict JSON values and stable record keys used across ops."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def object_value(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
        raise ValueError("expected a JSON object")
    return value


def nonempty(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field}: nonempty text required")
    return value.strip()


def number(value: Any) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("positive issue/PR number required")
    return value


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()
