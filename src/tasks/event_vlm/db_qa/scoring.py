"""Typed scorer for DB-derived QA records (reusable for evaluation and RL rewards)."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .schema import AnswerSpec, DbQaRecord

_NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


@dataclass(frozen=True)
class ScoredItem:
    """Single scored prediction against a DbQaRecord."""

    question_id: str
    question_type: str
    provenance_tier: str
    match_point_key: str
    answer_bucket: str
    correct: bool
    parse_error: bool
    abs_error: float | None = None
    parsed_value: Any = None


def _normalize_text(text: str) -> str:
    return text.strip().lower().strip("\"'`.,:;!?")


def score_answer(spec: AnswerSpec, prediction_text: str) -> tuple[bool, bool, float | None, Any]:
    """Return (correct, parse_error, abs_error, parsed_value) for one prediction."""
    raw = prediction_text.strip()
    if not raw:
        return False, True, None, None

    if spec.answer_type == "contact_a1":
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            return False, True, None, None
        if not isinstance(obj, dict):
            return False, True, None, None
        keys = ("status", "kind", "subtype")
        if any(k not in obj for k in keys):
            return False, True, None, obj
        expected = spec.value
        correct = all(obj.get(k) == expected.get(k) for k in keys)
        return correct, False, None, {k: obj.get(k) for k in keys}

    if spec.answer_type == "enum":
        norm = _normalize_text(raw)
        if spec.allowed_values is not None and norm not in spec.allowed_values:
            # Also accept JSON wrapper {"answer": "..."} deterministically if valid.
            if raw.startswith("{"):
                try:
                    wrapped = json.loads(raw)
                except json.JSONDecodeError:
                    return False, True, None, norm
                if isinstance(wrapped, dict) and isinstance(wrapped.get("answer"), str):
                    norm = _normalize_text(wrapped["answer"])
            if norm not in spec.allowed_values:
                return False, True, None, norm
        return norm == _normalize_text(str(spec.value)), False, None, norm

    if spec.answer_type == "integer":
        match = _NUMBER_RE.fullmatch(raw)
        if match is None:
            if raw.startswith("{"):
                try:
                    wrapped = json.loads(raw)
                except json.JSONDecodeError:
                    return False, True, None, None
                if isinstance(wrapped, dict) and isinstance(wrapped.get("answer"), int) and not isinstance(wrapped.get("answer"), bool):
                    val = int(wrapped["answer"])
                    return val == int(spec.value), False, float(abs(val - int(spec.value))), val
            return False, True, None, None
        try:
            val_float = float(match.group(0))
            if not val_float.is_integer():
                return False, True, None, None
            val = int(val_float)
        except ValueError:
            return False, True, None, None
        return val == int(spec.value), False, float(abs(val - int(spec.value))), val

    if spec.answer_type == "seconds":
        cleaned = raw.rstrip("sS").strip()
        match = _NUMBER_RE.fullmatch(cleaned)
        if match is None:
            if raw.startswith("{"):
                try:
                    wrapped = json.loads(raw)
                except json.JSONDecodeError:
                    return False, True, None, None
                if isinstance(wrapped, dict) and isinstance(wrapped.get("answer"), (int, float)) and not isinstance(wrapped.get("answer"), bool):
                    sec_val = float(wrapped["answer"])
                else:
                    return False, True, None, None
            else:
                return False, True, None, None
        else:
            sec_val = float(match.group(0))
        if not math.isfinite(sec_val):
            return False, True, None, None
        err = abs(sec_val - float(spec.value))
        tol = float(spec.tolerance or 0.125)
        return err <= tol + 1e-9, False, round(err, 6), round(sec_val, 6)

    raise ValueError(f"Unsupported answer_type: {spec.answer_type}")


def score_predictions(
    records: Sequence[DbQaRecord],
    predictions_by_question_id: Mapping[str, str],
) -> dict[str, Any]:
    """Score predictions with breakdowns by question_type, provenance_tier, and bucket."""
    items: list[ScoredItem] = []
    for rec in records:
        pred = predictions_by_question_id.get(rec.question_id, "")
        correct, parse_error, abs_error, parsed_value = score_answer(rec.answer, pred)
        items.append(
            ScoredItem(
                question_id=rec.question_id,
                question_type=rec.question_type,
                provenance_tier=rec.provenance_tier,
                match_point_key=rec.match_point_key,
                answer_bucket=rec.answer.answer_bucket,
                correct=correct,
                parse_error=parse_error,
                abs_error=abs_error,
                parsed_value=parsed_value,
            )
        )

    def _summarize(group: Sequence[ScoredItem]) -> dict[str, Any]:
        n = len(group)
        acc = sum(1 for x in group if x.correct) / n if n else 0.0
        parse_errors = sum(1 for x in group if x.parse_error)
        abs_errors = [x.abs_error for x in group if x.abs_error is not None]
        return {
            "count": n,
            "unique_points": len({x.match_point_key for x in group}),
            "accuracy": round(acc, 6),
            "parse_errors": parse_errors,
            "mae": round(sum(abs_errors) / len(abs_errors), 6) if abs_errors else None,
        }

    by_qtype: dict[str, list[ScoredItem]] = defaultdict(list)
    by_tier: dict[str, list[ScoredItem]] = defaultdict(list)
    by_qtype_bucket: dict[str, dict[str, list[ScoredItem]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for item in items:
        by_qtype[item.question_type].append(item)
        by_tier[item.provenance_tier].append(item)
        by_qtype_bucket[item.question_type][item.answer_bucket].append(item)

    return {
        "overall": _summarize(items),
        "by_question_type": {
            qtype: _summarize(group) for qtype, group in sorted(by_qtype.items())
        },
        "by_provenance_tier": {
            tier: _summarize(group) for tier, group in sorted(by_tier.items())
        },
        "by_question_type_and_bucket": {
            qtype: {
                bucket: _summarize(group)
                for bucket, group in sorted(buckets.items())
            }
            for qtype, buckets in sorted(by_qtype_bucket.items())
        },
    }
