"""Score saved generation text without loading a model or any video."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
from statistics import median
from typing import Annotated, Any, Literal, Self, get_args

from pydantic import Field, StringConstraints, ValidationError, model_validator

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

from ..contact_tool import (
    ARGUMENTS,
    THINK_END,
    TOOL_OPEN,
    ContactToolError,
    parse_contact_tool,
)

Engine = Literal["transformers", "vllm"]
FinishReason = Literal["stop", "length"]
AnswerFormat = Literal["free", "clarified", "tool_call"]
Status = Literal[
    "resolved", "no_event", "unresolved", "parse_error", "invalid_label", "truncated"
]
STATUSES: tuple[Status, ...] = get_args(Status)
Seconds = Annotated[float, Field(ge=0)]
DEFAULT_MAX_NEW_TOKENS = 1024


class SamplingSettings(Record):
    temperature: Annotated[float, Field(gt=0)]
    top_p: Annotated[float, Field(gt=0, le=1)]
    top_k: PositiveInt
    presence_penalty: float | None = Field(
        default=None, ge=-2, le=2, exclude_if=lambda value: value is None
    )
    min_p: float | None = Field(
        default=None, ge=0, le=1, exclude_if=lambda value: value is None
    )
    repetition_penalty: float | None = Field(
        default=None, gt=0, exclude_if=lambda value: value is None
    )


class GenerationSettings(Record):
    max_new_tokens: PositiveInt = DEFAULT_MAX_NEW_TOKENS
    max_length: PositiveInt = 8192
    do_sample: bool = False
    enable_thinking: bool = False
    sampling: SamplingSettings | None = None
    sampling_source: Nonempty | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    seed: NonNegativeInt | None = None
    answer_format: AnswerFormat = "free"

    @model_validator(mode="after")  # type: ignore[untyped-decorator]
    def validate_sampling(self) -> Self:
        if (self.do_sample, self.sampling is not None, self.seed is not None) != (
            self.enable_thinking,
        ) * 3:
            raise ValueError("Thinking requires sampling parameters and a seed")
        if self.sampling_source is not None and self.sampling is None:
            raise ValueError("A sampling source requires sampling parameters")
        if self.max_new_tokens >= self.max_length:
            raise ValueError("Generation needs room in the context for the prompt")
        return self


class RawPrediction(Record):
    schema_version: Literal["event_vlm.eval_prediction.v1"] = (
        "event_vlm.eval_prediction.v1"
    )
    split: Literal["val"] = "val"
    dataset_sha256: Sha256
    candidate_id: Nonempty
    sample_index: NonNegativeInt | None = None
    source: Source
    reference: ContactLabel
    label_disputed: bool
    model: Nonempty
    revision: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
    model_files_sha256: Sha256 | None = None
    checkpoint: Nonempty | None
    engine: Engine
    input: InputSettings
    input_sha256: Sha256
    question_sha256: Sha256
    show_upstream_kind: bool
    generation: GenerationSettings
    request_seed: NonNegativeInt | None = None
    text: str
    thinking_text: str | None = None
    final_answer: str | None = None
    thinking_tokens: NonNegativeInt | None = None
    thinking_end_token_id: NonNegativeInt | None = None
    prompt_tokens: PositiveInt
    visual_tokens: PositiveInt
    generated_tokens: NonNegativeInt
    finish_reason: FinishReason | None = None
    stop_token_id: NonNegativeInt | None = None
    tool_parser_mismatch: bool = False
    batch_size: PositiveInt
    prepare_seconds: Seconds
    prepare_work_seconds: Seconds | None = None
    inference_seconds: Seconds
    peak_vram_mib: NonNegativeInt | None
    peak_vram_unavailable_reason: Nonempty | None = None

    @model_validator(mode="after")  # type: ignore[untyped-decorator]
    def validate_thinking_output(self) -> Self:
        if self.generation.enable_thinking and (
            self.thinking_text is None
            or self.thinking_tokens is None
            or self.finish_reason is None
        ):
            raise ValueError(
                "Thinking predictions must record reasoning, token count and finish reason"
            )
        return self


@dataclass(frozen=True)
class Prediction:
    status: Status
    label: ContactLabel | None = None
    parse_error_reason: str | None = field(default=None, compare=False)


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
        return Prediction("parse_error", parse_error_reason="invalid_json")
    if not isinstance(value, dict):
        return Prediction("parse_error", parse_error_reason="not_an_object")
    if (
        value.keys() != set(ARGUMENTS)
        or not isinstance(value["status"], str)
        or any(
            value[key] is not None and not isinstance(value[key], str)
            for key in ("kind", "subtype")
        )
    ):
        return Prediction("parse_error", parse_error_reason="wrong_keys_or_types")
    try:
        label = ContactLabel.model_validate(value)
    except ValidationError:
        return Prediction("invalid_label")
    return Prediction(label.status, label)


def _answer_text(row: RawPrediction) -> str | None:
    if not row.generation.enable_thinking:
        return row.text
    answer = row.final_answer
    if answer is None:
        if row.thinking_end_token_id is not None or row.thinking_text != row.text:
            raise ValueError(
                f"Saved thinking split differs from raw output: {row.candidate_id}"
            )
        # Records that predate the token ID cannot disambiguate a literal marker.
        if (
            THINK_END in row.text
            and "thinking_end_token_id" not in row.model_fields_set
        ):
            raise ValueError(
                f"Saved thinking boundary is ambiguous: {row.candidate_id}"
            )
        return None
    if row.thinking_end_token_id is None and row.text.count(THINK_END) != 1:
        raise ValueError(
            f"Saved thinking boundary is ambiguous or missing: {row.candidate_id}"
        )
    if row.thinking_text is None or row.text != row.thinking_text + THINK_END + answer:
        raise ValueError(
            f"Saved thinking split differs from raw output: {row.candidate_id}"
        )
    return answer


def _parse_row(row: RawPrediction) -> Prediction:
    answer = _answer_text(row)
    if answer is None:
        if row.finish_reason == "length":
            return Prediction("truncated")
        reason = (
            "missing_call"
            if row.generation.answer_format == "tool_call"
            else "missing_final_answer"
        )
        return Prediction("parse_error", parse_error_reason=reason)
    if row.generation.answer_format == "tool_call":
        if row.tool_parser_mismatch:
            return Prediction("parse_error", parse_error_reason="parser_mismatch")
        try:
            return parse_prediction(parse_contact_tool(answer))
        except ContactToolError as error:
            return Prediction("parse_error", parse_error_reason=error.reason)
    return parse_prediction(answer)


def _tool_limit_stage(row: RawPrediction) -> str:
    answer = _answer_text(row)
    if answer is None:
        return "reasoning"
    if TOOL_OPEN not in answer:
        return "before_tool_call"
    if "</tool_call>" in answer:
        return "after_tool_call"
    if "<parameter" in answer and answer.count("</parameter>") < len(ARGUMENTS):
        return "tool_arguments"
    return "tool_envelope"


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
                    r.model_files_sha256,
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
    statuses: Sequence[Status],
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
    predicted_labels = (*labels, *statuses[1:])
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


def _summarize(
    rows: Sequence[tuple[RawPrediction, Prediction]],
    statuses: Sequence[Status],
    answer_format: AnswerFormat,
) -> dict[str, Any]:
    counts = Counter(prediction.status for _, prediction in rows)
    status_pairs: Counter[tuple[str, str]] = Counter(
        (row.reference.status, prediction.status) for row, prediction in rows
    )
    count = len(rows)
    prepared = sum(r.prepare_seconds for r, _ in rows)
    generated = sum(r.inference_seconds for r, _ in rows)
    peak_unavailable = sorted(
        {
            r.peak_vram_unavailable_reason
            for r, _ in rows
            if r.peak_vram_unavailable_reason is not None
        }
    )
    metrics: dict[str, Any] = {
        "count": count,
        "status_counts": {status: counts[status] for status in statuses},
        "status_confusion": _confusion(status_pairs, get_args(ContactStatus), statuses),
        "rejection_rate": _ratio(counts["no_event"] + counts["unresolved"], count),
        "parse_error_rate": _ratio(counts["parse_error"], count),
        "parse_error_reasons": dict(
            sorted(
                Counter(
                    prediction.parse_error_reason
                    for _, prediction in rows
                    if prediction.parse_error_reason is not None
                ).items()
            )
        ),
        "format_completion_rate": _ratio(
            count - counts["parse_error"] - counts["truncated"], count
        ),
        "invalid_label_rate": _ratio(counts["invalid_label"], count),
        "kind": _classification(rows, "kind", EVENT_CLASSES_V4, statuses),
        "subtype": _classification(rows, "subtype", EVENT_SUBTYPES_V4, statuses),
        "performance": {
            "prompt_tokens": sum(r.prompt_tokens for r, _ in rows),
            "visual_tokens": sum(r.visual_tokens for r, _ in rows),
            "generated_tokens": sum(r.generated_tokens for r, _ in rows),
            "prepare_seconds": prepared,
            "inference_seconds": generated,
            "samples_per_inference_second": _ratio(count, generated),
            "samples_per_second": _ratio(count, prepared + generated),
            "peak_vram_mib": None
            if peak_unavailable
            else max(
                (r.peak_vram_mib for r, _ in rows if r.peak_vram_mib is not None),
                default=None,
            ),
        },
    }
    if peak_unavailable:
        metrics["performance"]["peak_vram_unavailable_reasons"] = peak_unavailable
    if "truncated" in statuses:
        thinking_tokens = sorted(
            r.thinking_tokens for r, _ in rows if r.thinking_tokens is not None
        )
        reached_limit = sum(r.finish_reason == "length" for r, _ in rows)
        metrics["thinking"] = {
            "mean_tokens": _ratio(sum(thinking_tokens), len(thinking_tokens)),
            "median_tokens": median(thinking_tokens) if thinking_tokens else None,
            "p95_tokens": thinking_tokens[ceil(0.95 * len(thinking_tokens)) - 1]
            if thinking_tokens
            else None,
            "max_tokens": max(thinking_tokens, default=None),
            "truncated_rate": _ratio(counts["truncated"], count),
            "token_limit_count": reached_limit,
            "token_limit_rate": _ratio(reached_limit, count),
            "seconds_per_sample": _ratio(prepared + generated, count),
        }
        metrics["performance"]["thinking_tokens"] = sum(thinking_tokens)
    finish_reasons = Counter(
        r.finish_reason for r, _ in rows if r.finish_reason is not None
    )
    if finish_reasons:
        metrics["finish_reason_counts"] = {
            reason: finish_reasons[reason] for reason in get_args(FinishReason)
        }
    if answer_format == "tool_call":
        limits = Counter(
            _tool_limit_stage(r) for r, _ in rows if r.finish_reason == "length"
        )
        metrics["tool_token_limit_stages"] = dict(sorted(limits.items()))
    preparation = [
        r.prepare_work_seconds for r, _ in rows if r.prepare_work_seconds is not None
    ]
    if preparation:
        metrics["performance"]["prepare_work_seconds"] = sum(preparation)
    return metrics


def score(rows: Sequence[RawPrediction]) -> dict[str, Any]:
    _index(rows)
    if all(row.sample_index is not None for row in rows):
        rows = sorted(rows, key=lambda row: row.sample_index or 0)
    parsed = [(row, _parse_row(row)) for row in rows]
    statuses = STATUSES if rows[0].generation.enable_thinking else STATUSES[:-1]
    answer_format = rows[0].generation.answer_format
    return {
        "schema_version": "event_vlm.eval_metrics.v1",
        "overall": _summarize(parsed, statuses, answer_format),
        "by_source": {
            source: _summarize(
                [
                    (row, prediction)
                    for row, prediction in parsed
                    if row.source == source
                ],
                statuses,
                answer_format,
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
        b = right[candidate]
        if (
            a.model_files_sha256
            and b.model_files_sha256
            and a.model_files_sha256 != b.model_files_sha256
        ):
            raise ValueError(f"Parity model files differ for {candidate}")
        if a.model_dump(include=keys) != b.model_dump(include=keys):
            raise ValueError(f"Parity input differs for {candidate}")
    pairs = [
        (_parse_row(a), _parse_row(right[candidate])) for candidate, a in left.items()
    ]
    outcome_matches = sum(a == b for a, b in pairs)
    text_matches = sum(a.text == right[candidate].text for candidate, a in left.items())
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
        "outcome_matches": outcome_matches,
        "outcome_agreement": outcome_matches / count,
        "text_matches": text_matches,
        "text_agreement": text_matches / count,
        "parse_error_rate_difference": parse_diff,
        "reference_samples_per_second": _ratio(count, base_seconds),
        "optimized_samples_per_second": _ratio(count, optimized_seconds),
        "speedup": _ratio(base_seconds, optimized_seconds),
        "passed": outcome_matches / count >= 0.95,
    }
