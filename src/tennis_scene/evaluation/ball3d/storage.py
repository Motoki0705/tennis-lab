"""Resolve archived bundle paths and read their JSON metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def checked_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError("Artifact path escapes its directory")
    return path


def read_json(path: Path) -> dict[str, Any]:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid(value: str) -> None:
        raise ValueError(f"Nonfinite JSON value: {value}")

    value = json.loads(
        path.read_text(), object_pairs_hook=pairs, parse_constant=invalid
    )
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value
