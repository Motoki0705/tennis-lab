"""Describe the realized output length and vLLM termination counts."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any

import numpy as np


def generation_diagnostics(
    lengths: Iterable[int], *, truncated: int, context_limited_questions: int
) -> dict[str, Any]:
    counts = Counter(lengths)
    values = list(counts.elements())
    p50, p90, p95 = np.asarray(np.quantile(values, (0.50, 0.90, 0.95)))
    return {
        "completions": len(values),
        "truncated_completions": truncated,
        "truncation_rate": truncated / len(values),
        "context_limited_questions": context_limited_questions,
        "generated_tokens": sum(values),
        "output_tokens": {
            "min": min(values),
            "p50": float(p50),
            "p90": float(p90),
            "p95": float(p95),
            "max": max(values),
            "counts": dict(sorted(counts.items())),
        },
    }
