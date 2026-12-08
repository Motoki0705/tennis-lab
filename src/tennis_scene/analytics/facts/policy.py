"""Derive and load a frozen hold policy from independent train comparisons."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from fractions import Fraction
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from src.tennis_scene.analytics.facts.contracts import FactRecord

if TYPE_CHECKING:
    from src.tennis_scene.analytics.export import Record

POLICY_VERSION = "analytics_fact_policy.v1"
GroupKey = tuple[str, str, str | None]


class PolicyDecision(StrEnum):
    RELAX = "relax"
    ESTIMATE = "estimate"
    REJECT = "reject"


@dataclass(frozen=True)
class Thresholds:
    relax_min_accuracy: float = 0.90
    reject_below_accuracy: float = 0.70
    min_comparisons: int = 10

    def __post_init__(self) -> None:
        if not 0 <= self.reject_below_accuracy <= self.relax_min_accuracy <= 1:
            raise ValueError(
                "Accuracy thresholds must satisfy 0 <= reject <= relax <= 1"
            )
        if type(self.min_comparisons) is not int or self.min_comparisons < 1:
            raise ValueError("Minimum comparisons must be a positive integer")

    def decide(self, correct: int, compared: int) -> PolicyDecision | None:
        if compared == 0:
            return None
        if compared < self.min_comparisons:
            return PolicyDecision.ESTIMATE
        accuracy = Fraction(correct, compared)
        if accuracy >= Fraction(str(self.relax_min_accuracy)):
            return PolicyDecision.RELAX
        if accuracy < Fraction(str(self.reject_below_accuracy)):
            return PolicyDecision.REJECT
        return PolicyDecision.ESTIMATE


def group_key(record: FactRecord) -> GroupKey:
    assert record.hold_reason is not None
    return (
        record.kind,
        record.hold_reason,
        record.prediction.source.kind if record.prediction is not None else None,
    )


def group_fields(key: GroupKey) -> Record:
    kind, reason, source = key
    return {"kind": kind, "hold_reason": reason, "prediction_source_kind": source}


def _key(row: Mapping[str, Any]) -> GroupKey:
    kind, reason, source = (
        row["kind"],
        row["hold_reason"],
        row["prediction_source_kind"],
    )
    if (
        not isinstance(kind, str)
        or not kind
        or not isinstance(reason, str)
        or not reason
    ):
        raise ValueError("A hold group requires a fact kind and hold reason")
    if source is not None and (not isinstance(source, str) or not source):
        raise ValueError("Invalid prediction source kind")
    return kind, reason, source


def _group(
    row: Record,
    count: int,
    correct: int,
    wrong: int,
    compared: int,
    thresholds: Thresholds,
) -> Record:
    key = _key(row)
    if (
        any(
            type(value) is not int or value < 0
            for value in (count, correct, wrong, compared)
        )
        or compared > count
        or correct + wrong != compared
        or (key[2] is None and compared)
    ):
        raise ValueError(f"Inconsistent comparison counts for hold group {key}")
    return {
        **group_fields(key),
        "count": count,
        "compared": compared,
        "correct": correct,
        "wrong": wrong,
        "accuracy": correct / compared if compared else None,
        "decision": thresholds.decide(correct, compared),
    }


DEFAULT_THRESHOLDS = Thresholds()


def derive_policy(
    audit_bytes: bytes, thresholds: Thresholds = DEFAULT_THRESHOLDS
) -> bytes:
    audit = json.loads(audit_bytes)
    if "held_prediction_groups" not in audit:
        raise ValueError(
            "Audit is missing prediction-source groups. Rerun facts audit."
        )
    if "train" not in audit["scored_splits"]:
        raise ValueError("Policy derivation requires a scored train split")
    groups = {}
    for row in audit["held_prediction_groups"]:
        if row["split"] != "train":
            continue
        key = _key(row)
        if key in groups:
            raise ValueError(f"Duplicate train hold group {key}")
        groups[key] = _group(
            row,
            row["count"],
            row["held_prediction_correct"],
            row["held_prediction_wrong"],
            row["held_prediction_evaluated"],
            thresholds,
        )
    if not audit["inputs"]["ingest"]["input_mode"]:
        raise ValueError("Audit does not identify the input configuration")
    from src.tennis_scene.analytics.export import json_export_bytes

    payload: bytes = json_export_bytes(
        {
            "schema_version": POLICY_VERSION,
            "audit_sha256": sha256(audit_bytes).hexdigest(),
            "thresholds": asdict(thresholds),
            "training": {
                "split": "train",
                "scope": audit["scope"],
                "inputs": audit["inputs"],
            },
            "groups": [
                groups[key]
                for key in sorted(groups, key=lambda key: (*key[:2], key[2] or ""))
            ],
        }
    )
    return payload


@dataclass(frozen=True)
class FactPolicy:
    """The digest identifies the exact policy bytes used by a reader."""

    sha256: str
    training_scope: Record
    training_inputs: Record
    decisions: Mapping[GroupKey, PolicyDecision | None]

    @property
    def statistics_mode(self) -> str | None:
        mode = self.training_inputs.get("statistics_mode")
        if mode is not None and (not isinstance(mode, str) or not mode):
            raise ValueError("Policy has an invalid statistics mode")
        return mode

    @property
    def input_mode(self) -> str:
        mode = self.training_inputs["ingest"]["input_mode"]
        if not isinstance(mode, str) or not mode:
            raise ValueError("Policy does not identify the input configuration")
        return mode

    @classmethod
    def load(cls, payload: bytes) -> FactPolicy:
        policy = json.loads(payload)
        if (
            policy.get("schema_version") != POLICY_VERSION
            or policy["training"]["split"] != "train"
        ):
            raise ValueError("Expected a v1 fact policy derived from train")
        thresholds = Thresholds(**policy["thresholds"])
        decisions = {}
        for row in policy["groups"]:
            key = _key(row)
            expected = _group(
                row,
                row["count"],
                row["correct"],
                row["wrong"],
                row["compared"],
                thresholds,
            )
            if row != expected or key in decisions:
                raise ValueError(f"Invalid or duplicate policy hold group {key}")
            decisions[key] = expected["decision"]
        return cls(
            sha256(payload).hexdigest(),
            policy["training"]["scope"],
            policy["training"]["inputs"],
            decisions,
        )
