"""Typed scorer for DB-derived QA records (reusable for evaluation and RL rewards)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from src.tasks.event_vlm.evaluation.scoring import parse_prediction
from src.utils.sampling_metrics import compute_pass_at_k

from .schema import AnswerSpec, DbQaRecord, QaRecord

DB_QA_SCORER_VERSION = "event_vlm.db_qa_scorer.v1"

_INT_RE = re.compile(r"[-+]?\d+")
_DECIMAL_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_MAX_SCORABLE_ABS_INT = 10**18


@dataclass(frozen=True)
class ScoredItem:
    """Single scored prediction against a DbQaRecord."""

    question_id: str
    question_type: str
    adoption: str
    legacy: bool
    match_point_key: str
    answer_bucket: str
    correct: bool
    parse_error: bool
    abs_error: float | None = None
    parsed_value: Any = None


def _normalize_text(text: str) -> str:
    return text.strip().lower().strip("\"'`.,:;!?")


def _parse_exact_int(raw: str) -> int | None:
    if _INT_RE.fullmatch(raw) is not None:
        try:
            val = int(raw)
        except ValueError:
            return None
        return val if abs(val) <= _MAX_SCORABLE_ABS_INT else None
    if raw.startswith("{"):
        try:
            wrapped = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return None
        if isinstance(wrapped, dict):
            ans = wrapped.get("answer")
            if isinstance(ans, int) and not isinstance(ans, bool):
                return ans if abs(ans) <= _MAX_SCORABLE_ABS_INT else None
    return None


def _parse_finite_seconds(raw: str) -> float | None:
    cleaned = raw.rstrip("sS").strip()
    if _DECIMAL_RE.fullmatch(cleaned) is not None:
        try:
            dec = Decimal(cleaned)
            val = float(dec)
        except (InvalidOperation, OverflowError, ValueError):
            return None
        return val if math.isfinite(val) else None
    if raw.startswith("{"):
        try:
            wrapped = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return None
        if isinstance(wrapped, dict):
            ans = wrapped.get("answer")
            if isinstance(ans, (int, float)) and not isinstance(ans, bool):
                try:
                    val = float(ans)
                except (OverflowError, ValueError):
                    return None
                return val if math.isfinite(val) else None
    return None


def score_answer(
    spec: AnswerSpec, prediction_text: str, *, round_parsed_seconds: bool = True
) -> tuple[bool, bool, float | None, Any]:
    """Return (correct, parse_error, abs_error, parsed_value) for one prediction.

    Never raises on malformed or out-of-range model outputs; classifies them as parse_error.
    Use unrounded parsed seconds for downstream binning. Correctness and reported error
    use the same precision regardless of the output representation.
    """
    raw = prediction_text.strip()
    if not raw:
        return False, True, None, None

    if spec.answer_type == "contact_a1":
        prediction = parse_prediction(raw)
        if prediction.label is None:
            return False, prediction.status == "parse_error", None, None
        obj = prediction.label.model_dump(mode="json")
        expected = spec.value
        correct = all(value == expected.get(key) for key, value in obj.items())
        return correct, False, None, obj

    if spec.answer_type == "enum":
        norm = _normalize_text(raw)
        if spec.allowed_values is not None and norm not in spec.allowed_values:
            if raw.startswith("{"):
                try:
                    wrapped = json.loads(raw)
                except (json.JSONDecodeError, ValueError):
                    return False, True, None, norm
                if isinstance(wrapped, dict) and isinstance(wrapped.get("answer"), str):
                    norm = _normalize_text(wrapped["answer"])
            if norm not in spec.allowed_values:
                return False, True, None, norm
        return norm == _normalize_text(str(spec.value)), False, None, norm

    if spec.answer_type == "integer":
        int_val = _parse_exact_int(raw)
        if int_val is None:
            return False, True, None, None
        expected_int = int(spec.value)
        return (
            int_val == expected_int,
            False,
            float(abs(int_val - expected_int)),
            int_val,
        )

    if spec.answer_type == "seconds":
        sec_val = _parse_finite_seconds(raw)
        if sec_val is None:
            return False, True, None, None
        err = abs(sec_val - float(spec.value))
        tol = float(spec.tolerance or 0.125)
        parsed = round(sec_val, 6) if round_parsed_seconds else sec_val
        return err <= tol + 1e-9, False, round(err, 6), parsed

    raise ValueError(f"Unsupported answer_type: {spec.answer_type}")


def score_predictions(
    records: Sequence[QaRecord],
    predictions_by_question_id: Mapping[str, str],
) -> dict[str, Any]:
    """Score predictions with breakdowns by question_type, adoption, and bucket."""
    items: list[ScoredItem] = []
    for rec in records:
        pred = predictions_by_question_id.get(rec.question_id, "")
        correct, parse_error, abs_error, parsed_value = score_answer(rec.answer, pred)
        items.append(
            ScoredItem(
                question_id=rec.question_id,
                question_type=rec.question_type,
                adoption=rec.provenance_tier
                if isinstance(rec, DbQaRecord)
                else rec.adoption_basis,
                legacy=isinstance(rec, DbQaRecord),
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
    by_adoption: dict[str, dict[str, list[ScoredItem]]] = defaultdict(
        lambda: defaultdict(list)
    )
    by_qtype_bucket: dict[str, dict[str, list[ScoredItem]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for item in items:
        by_qtype[item.question_type].append(item)
        breakdown = "by_provenance_tier" if item.legacy else "by_adoption_basis"
        by_adoption[breakdown][item.adoption].append(item)
        by_qtype_bucket[item.question_type][item.answer_bucket].append(item)

    return {
        "overall": _summarize(items),
        "by_question_type": {
            qtype: _summarize(group) for qtype, group in sorted(by_qtype.items())
        },
        **{
            name: {basis: _summarize(group) for basis, group in sorted(groups.items())}
            for name, groups in by_adoption.items()
        },
        "by_question_type_and_bucket": {
            qtype: {
                bucket: _summarize(group) for bucket, group in sorted(buckets.items())
            }
            for qtype, buckets in sorted(by_qtype_bucket.items())
        },
    }


def score_sampled_predictions(
    records: Sequence[QaRecord],
    predictions: Mapping[str, Sequence[str]],
    *,
    n: int,
) -> dict[str, Any]:
    """Estimate pass@k and vote among valid, typed answers in generation order."""
    by_type: dict[str, list[tuple[int, bool]]] = defaultdict(list)
    overall = []
    for record in records:
        samples = predictions[record.question_id]
        if len(samples) != n:
            raise ValueError(f"Expected {n} samples for {record.question_id}")
        correct_count = 0
        votes: Counter[Hashable] = Counter()
        correct_by_answer: dict[Hashable, bool] = {}
        for sample in samples:
            correct, parse_error, _, parsed = score_answer(
                record.answer, sample, round_parsed_seconds=False
            )
            correct_count += correct
            if parse_error or parsed is None:
                continue
            key = tuple(sorted(parsed.items())) if isinstance(parsed, dict) else parsed
            votes[key] += 1
            correct_by_answer[key] = correct
        majority_correct = bool(votes and correct_by_answer[votes.most_common(1)[0][0]])
        result = (correct_count, majority_correct)
        overall.append(result)
        by_type[record.question_type].append(result)

    def summarize(group: Sequence[tuple[int, bool]]) -> dict[str, Any]:
        return {
            "count": len(group),
            "n_samples": n,
            "pass@1": round(
                sum(compute_pass_at_k(n, c, 1) for c, _ in group) / len(group), 6
            ),
            f"pass@{n}": round(
                sum(compute_pass_at_k(n, c, n) for c, _ in group) / len(group), 6
            ),
            "majority_vote": round(
                sum(majority for _, majority in group) / len(group), 6
            ),
        }

    return {
        "overall": summarize(overall),
        "by_question_type": {
            kind: summarize(group) for kind, group in sorted(by_type.items())
        },
    }
