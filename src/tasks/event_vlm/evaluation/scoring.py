"""Score saved generation text without loading a model or any video."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, get_args

from pydantic import Field, StringConstraints, ValidationError

from src.tasks.event_vlm.inputs import InputSettings
from src.tasks.event_vlm.schema import (
    ContactLabel,
    ContactStatus,
    Nonempty,
    NonNegativeInt,
    PositiveInt,
    Record,
    Sha256,
    Source,
)
from src.tennis_scene.ball_event_labels import EVENT_CLASSES_V4, EVENT_SUBTYPES_V4

Engine = Literal["transformers", "vllm"]
Status = Literal["resolved", "no_event", "unresolved", "parse_error", "invalid_label"]
STATUSES: tuple[Status, ...] = get_args(Status)
Seconds = Annotated[float, Field(ge=0)]


class GenerationSettings(Record):
    max_new_tokens: PositiveInt = 128
    max_length: PositiveInt = 8192
    do_sample: Literal[False] = False
    enable_thinking: Literal[False] = False


class RawPrediction(Record):
    schema_version: Literal["event_vlm.eval_prediction.v1"] = (
        "event_vlm.eval_prediction.v1"
    )
    split: Literal["val"] = "val"
    dataset_sha256: Sha256
    candidate_id: Nonempty
    source: Source
    reference: ContactLabel
    label_disputed: bool
    model: Nonempty
    revision: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
    checkpoint: Nonempty | None
    engine: Engine
    input: InputSettings
    input_sha256: Sha256
    question_sha256: Sha256
    show_upstream_kind: bool
    generation: GenerationSettings
    text: str
    prompt_tokens: PositiveInt
    visual_tokens: PositiveInt
    generated_tokens: NonNegativeInt
    batch_size: PositiveInt
    prepare_seconds: Seconds
    inference_seconds: Seconds
    peak_vram_mib: NonNegativeInt | None


@dataclass(frozen=True)
class Prediction:
    status: Status
    label: ContactLabel | None = None


def _unique_keys(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Repeated JSON key: {key}")
        result[key] = value
    return result


def parse_prediction(text: str) -> Prediction:
    try:
        value = json.loads(text, object_pairs_hook=_unique_keys)
    except (ValueError, RecursionError):
        return Prediction("parse_error")
    if (
        not isinstance(value, dict)
        or value.keys() != {"status", "kind", "subtype"}
        or not isinstance(value["status"], str)
        or any(
            value[key] is not None and not isinstance(value[key], str)
            for key in ("kind", "subtype")
        )
    ):
        return Prediction("parse_error")
    try:
        label = ContactLabel.model_validate(value)
    except ValidationError:
        return Prediction("invalid_label")
    return Prediction(label.status, label)


def read_raw(path: Path) -> list[RawPrediction]:
    with path.open(encoding="utf-8") as handle:
        return [RawPrediction.model_validate_json(line) for line in handle]


def _index(rows: Sequence[RawPrediction]) -> dict[str, RawPrediction]:
    if not rows:
        raise ValueError("No saved predictions")
    index = {row.candidate_id: row for row in rows}
    if len(index) != len(rows):
        raise ValueError("Repeated candidate IDs in saved predictions")
    if (
        len(
            {
                (
                    r.model,
                    r.revision,
                    r.checkpoint,
                    r.engine,
                    r.dataset_sha256,
                    r.generation,
                )
                for r in rows
            }
        )
        != 1
    ):
        raise ValueError("Saved predictions must come from a single evaluation run")
    return index


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def _confusion(
    pairs: Counter[tuple[str, str]], labels: Sequence[str], predictions: Sequence[str]
) -> dict[str, dict[str, int]]:
    return {
        truth: {predicted: pairs[truth, predicted] for predicted in predictions}
        for truth in labels
    }


def _classification(
    rows: Sequence[tuple[RawPrediction, Prediction]],
    field: Literal["kind", "subtype"],
    labels: Sequence[str],
) -> dict[str, Any]:
    pairs: Counter[tuple[str, str]] = Counter()
    for row, prediction in rows:
        truth = getattr(row.reference, field)
        if row.reference.status == "resolved":
            pred = (
                getattr(prediction.label, field)
                if prediction.status == "resolved"
                else prediction.status
            )
            pairs[truth, pred] += 1
    predicted_labels = (*labels, *STATUSES[1:])
    confusion = _confusion(pairs, labels, predicted_labels)
    per_class = {}
    supported_f1 = []
    for label in labels:
        support = sum(confusion[label].values())
        predicted = sum(pairs[truth, label] for truth in labels)
        correct = pairs[label, label]
        f1 = _ratio(2 * correct, support + predicted)
        per_class[label] = {
            "support": support,
            "predicted": predicted,
            "precision": _ratio(correct, predicted),
            "recall": _ratio(correct, support),
            "f1": f1,
        }
        if support:
            supported_f1.append(f1)
    return {
        "support": pairs.total(),
        "accuracy": _ratio(sum(pairs[label, label] for label in labels), pairs.total()),
        "macro_f1": _ratio(
            sum(value for value in supported_f1 if value is not None), len(supported_f1)
        ),
        "per_class": per_class,
        "confusion": confusion,
    }


def _summarize(rows: Sequence[tuple[RawPrediction, Prediction]]) -> dict[str, Any]:
    counts = Counter(prediction.status for _, prediction in rows)
    status_pairs: Counter[tuple[str, str]] = Counter(
        (row.reference.status, prediction.status) for row, prediction in rows
    )
    count = len(rows)
    prepared = sum(r.prepare_seconds for r, _ in rows)
    generated = sum(r.inference_seconds for r, _ in rows)
    return {
        "count": count,
        "status_counts": {status: counts[status] for status in STATUSES},
        "status_confusion": _confusion(status_pairs, get_args(ContactStatus), STATUSES),
        "rejection_rate": _ratio(counts["no_event"] + counts["unresolved"], count),
        "parse_error_rate": _ratio(counts["parse_error"], count),
        "invalid_label_rate": _ratio(counts["invalid_label"], count),
        "kind": _classification(rows, "kind", EVENT_CLASSES_V4),
        "subtype": _classification(rows, "subtype", EVENT_SUBTYPES_V4),
        "performance": {
            "prompt_tokens": sum(r.prompt_tokens for r, _ in rows),
            "visual_tokens": sum(r.visual_tokens for r, _ in rows),
            "generated_tokens": sum(r.generated_tokens for r, _ in rows),
            "prepare_seconds": prepared,
            "inference_seconds": generated,
            "samples_per_inference_second": _ratio(count, generated),
            "samples_per_second": _ratio(count, prepared + generated),
            "peak_vram_mib": max(
                (r.peak_vram_mib for r, _ in rows if r.peak_vram_mib is not None),
                default=None,
            ),
        },
    }


def score(rows: Sequence[RawPrediction]) -> dict[str, Any]:
    _index(rows)
    parsed = [(row, parse_prediction(row.text)) for row in rows]
    return {
        "schema_version": "event_vlm.eval_metrics.v1",
        "overall": _summarize(parsed),
        "by_source": {
            source: _summarize(
                [
                    (row, prediction)
                    for row, prediction in parsed
                    if row.source == source
                ]
            )
            for source in get_args(Source)
        },
    }


def compare(
    reference: Sequence[RawPrediction],
    optimized: Sequence[RawPrediction],
    *,
    count: int = 64,
) -> dict[str, Any]:
    left, right = _index(reference), _index(optimized)
    if left.keys() != right.keys() or len(left) != count:
        raise ValueError(f"Parity requires the same {count} candidates in both runs")
    keys = {
        "candidate_id",
        "dataset_sha256",
        "model",
        "revision",
        "checkpoint",
        "source",
        "reference",
        "input_sha256",
        "question_sha256",
        "show_upstream_kind",
        "generation",
    }
    for candidate, a in left.items():
        if a.model_dump(include=keys) != right[candidate].model_dump(include=keys):
            raise ValueError(f"Parity input differs for {candidate}")
    pairs = [
        (parse_prediction(a.text), parse_prediction(right[candidate].text))
        for candidate, a in left.items()
    ]
    matches = sum(a.label is not None and a.label == b.label for a, b in pairs)
    parse_diff = (
        abs(
            sum(a.status == "parse_error" for a, _ in pairs)
            - sum(b.status == "parse_error" for _, b in pairs)
        )
        / count
    )
    base_seconds = sum(r.prepare_seconds + r.inference_seconds for r in reference)
    optimized_seconds = sum(r.prepare_seconds + r.inference_seconds for r in optimized)
    return {
        "count": count,
        "label_matches": matches,
        "label_agreement": matches / count,
        "outcome_agreement": sum(a == b for a, b in pairs) / count,
        "parse_error_rate_difference": parse_diff,
        "reference_samples_per_second": _ratio(count, base_seconds),
        "optimized_samples_per_second": _ratio(count, optimized_seconds),
        "speedup": _ratio(base_seconds, optimized_seconds),
        "passed": matches / count >= 0.95 and parse_diff <= 0.02,
    }
