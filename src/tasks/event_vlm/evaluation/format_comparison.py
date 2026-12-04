"""Compare strict outcomes on the same candidates across answer formats."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any, get_args

from ..schema import Source
from .scoring import (
    STATUSES,
    Prediction,
    RawPrediction,
    _confusion,
    _index,
    _parse_row,
    score,
)


def compare_formats(
    reference: Sequence[RawPrediction],
    alternative: Sequence[RawPrediction],
    *,
    count: int = 64,
) -> dict[str, Any]:
    """Compare a free run with a second answer format on the same requests."""
    left, right = _index(reference), _index(alternative)
    if left.keys() != right.keys() or len(left) != count:
        raise ValueError(
            f"Format comparison requires the same {count} candidates in both runs"
        )
    variant = alternative[0].generation.answer_format
    if reference[0].generation.answer_format != "free" or variant == "free":
        raise ValueError(
            "Format comparison requires a free reference and an experimental format"
        )
    reference_weights = reference[0].model_files_sha256
    alternative_weights = alternative[0].model_files_sha256
    if (
        reference_weights is not None
        and alternative_weights is not None
        and reference_weights != alternative_weights
    ):
        raise ValueError("Format comparison model files differ")
    keys = {
        "dataset_sha256",
        "model",
        "revision",
        "checkpoint",
        "source",
        "reference",
        "label_disputed",
        "input",
        "input_sha256",
        "engine",
        "visual_tokens",
        "show_upstream_kind",
        "request_seed",
        "sample_index",
    }
    if variant != "clarified":
        keys.add("question_sha256")

    overall: Counter[tuple[str, str]] = Counter()
    by_source: dict[str, Counter[tuple[str, str]]] = {
        source: Counter() for source in get_args(Source)
    }
    candidates = []
    for a in sorted(
        left.values(), key=lambda row: (row.sample_index or 0, row.candidate_id)
    ):
        b = right[a.candidate_id]
        if a.model_dump(include=keys) != b.model_dump(
            include=keys
        ) or a.generation != b.generation.model_copy(update={"answer_format": "free"}):
            raise ValueError(f"Format comparison input differs for {a.candidate_id}")
        first, second = _parse_row(a), _parse_row(b)
        pair = (first.status, second.status)
        overall[pair] += 1
        by_source[a.source][pair] += 1
        candidates.append(
            {
                "candidate_id": a.candidate_id,
                "source": a.source,
                "reference": _outcome(first),
                "alternative": _outcome(second),
            }
        )
    return {
        "count": count,
        "alternative_format": variant,
        "reference_metrics": score(reference),
        "alternative_metrics": score(alternative),
        "transitions": _confusion(overall, STATUSES, STATUSES),
        "by_source_transitions": {
            source: _confusion(pairs, STATUSES, STATUSES)
            for source, pairs in by_source.items()
        },
        "candidates": candidates,
    }


def _outcome(prediction: Prediction) -> dict[str, Any]:
    return {
        "status": prediction.status,
        "label": prediction.label.model_dump(mode="json")
        if prediction.label is not None
        else None,
        "parse_error_reason": prediction.parse_error_reason,
    }
