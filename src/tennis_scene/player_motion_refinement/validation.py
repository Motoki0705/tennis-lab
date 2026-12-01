"""Verify the frozen validation settings before evaluating the test split."""

from __future__ import annotations

import json
import re
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Any

from src.tennis_scene.pipeline.provenance.artifacts import document_digest

SCHEMA = "player_motion_validation_record_v1"


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Validation record contains a duplicate JSON key")
    return value


def verify_validation_record(
    path: Path, expected_sha256: str, settings: dict[str, Any]
) -> dict[str, Any]:
    """Match the actual test settings against the independently pinned file."""
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("Expected a lowercase SHA-256 for the validation record")
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError("Validation record SHA-256 does not match the pinned digest")
    record = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
    if (
        not isinstance(record, dict)
        or set(record) != {"schema", "settings", "adoption_thresholds"}
        or record["schema"] != SCHEMA
    ):
        raise ValueError(f"Expected a {SCHEMA} JSON object")
    locked = record["settings"]
    if not isinstance(locked, dict) or set(locked) != settings.keys():
        raise ValueError("Validation record must contain exactly the test setting keys")
    differences = [
        key
        for key, value in settings.items()
        if document_digest(locked[key]) != document_digest(value)
    ]
    if differences:
        raise ValueError(
            "Test settings differ from the validation record: " + ", ".join(differences)
        )
    thresholds = record["adoption_thresholds"]
    if (
        not isinstance(thresholds, dict)
        or not thresholds
        or any(
            not name.strip()
            or not (type(value) is int or (type(value) is float and isfinite(value)))
            for name, value in thresholds.items()
        )
    ):
        raise ValueError("Validation record requires named, finite adoption thresholds")
    return {
        "schema": SCHEMA,
        "sha256": digest,
        "status": "matched",
        "adoption_thresholds": thresholds,
    }
