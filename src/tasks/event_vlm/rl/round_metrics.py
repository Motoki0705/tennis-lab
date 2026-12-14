"""Diagnostics for a single chunked GRPO round."""

from collections import Counter
from collections.abc import Collection
from math import ceil, fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from src.utils.io import read_jsonl, write_jsonl
from src.utils.sampling_metrics import classify_reward_group

from .grpo import ScoredRollout
from .rewards import split_thinking_completion

ROUND_METRICS = "round_metrics.jsonl"


def summarize_rollouts(
    groups: Collection[ScoredRollout], *, enable_thinking: bool
) -> dict[str, Any]:
    counts = Counter(
        classify_reward_group(
            [candidate.breakdown.reward for candidate in group.candidates],
            skipped_zero_var=group.skipped_zero_var,
        )
        for group in groups
    )
    candidates = [candidate for group in groups for candidate in group.candidates]
    lengths = sorted(candidate.completion_ids.numel() for candidate in candidates)
    total = len(candidates)
    return {
        "prompts": len(groups),
        "completions": total,
        "reward_mean": fsum(candidate.breakdown.reward for candidate in candidates)
        / total,
        "exact_acc": sum(candidate.breakdown.exact_correct for candidate in candidates)
        / total,
        "zero_variance_rate": 1 - counts["nonzero_variance"] / len(groups),
        "zero_variance": {
            "all_correct": counts["all_correct"],
            "all_incorrect": counts["all_incorrect"],
            "constant_partial": counts["constant_partial"],
        },
        "truncated_rate": sum(candidate.truncated for candidate in candidates) / total,
        "think_closed_rate": sum(
            candidate.breakdown.think_closed for candidate in candidates
        )
        / total,
        "thinking_end_tag_rate": sum(
            split_thinking_completion(candidate.completion_text, enable_thinking=True)[
                0
            ]
            for candidate in candidates
        )
        / total
        if enable_thinking
        else None,
        "avg_completion_tokens": sum(lengths) / total,
        "completion_tokens": {
            "min": lengths[0],
            **{f"p{p}": lengths[ceil(p * total / 100) - 1] for p in (50, 90, 95, 99)},
            "max": lengths[-1],
        },
    }


def write_round_metrics(path: Path, metrics: dict[str, Any]) -> None:
    """Record the current round atomically, replacing an uncommitted attempt."""
    round_number = metrics["round_number"]
    previous = read_jsonl(path) if path.is_file() else []
    previous = [record for record in previous if record["round_number"] < round_number]
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = write_jsonl(Path(temporary) / path.name, [*previous, metrics])
        staged.replace(path)
