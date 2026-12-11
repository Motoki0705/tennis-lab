"""Metrics for repeated generations and fixed groups of scalar rewards."""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from math import comb, log
from typing import Literal

RewardGroup = Literal[
    "all_correct", "all_incorrect", "constant_partial", "nonzero_variance"
]


def _check_counts(n: int, c: int) -> None:
    if n <= 0 or not 0 <= c <= n:
        raise ValueError(f"Invalid sample counts: n={n}, c={c}")


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimate of at least one correct answer in k draws."""
    _check_counts(n, c)
    if not 0 < k <= n:
        raise ValueError(f"Invalid pass@k parameters: n={n}, c={c}, k={k}")
    total = comb(n, k)
    return (total - comb(n - c, k)) / total


def cover_at_tau(correct_counts: Sequence[int], n: int, tau: float) -> float:
    """Fraction of questions whose empirical correct-answer rate meets tau."""
    if not correct_counts or not 0 <= tau <= 1:
        raise ValueError("Cover requires nonempty question counts and 0 <= tau <= 1")
    for c in correct_counts:
        _check_counts(n, c)
    return sum(c / n >= tau for c in correct_counts) / len(correct_counts)


@dataclass(frozen=True)
class AnswerEntropy:
    all_nats: float
    valid_nats: float | None
    valid_count: int


def empirical_entropy(counts: Counter[Hashable]) -> float | None:
    """Shannon entropy in nats given observed category counts."""
    if any(count < 0 for count in counts.values()):
        raise ValueError("Entropy requires nonnegative category counts")
    n = counts.total()
    if not n:
        return None
    probabilities = (count / n for count in counts.values() if count)
    return sum(-p * log(p) for p in probabilities)


def answer_entropy(
    categories: Sequence[Hashable], *, failures: frozenset[Hashable]
) -> AnswerEntropy:
    """Measure both the full and the conditional valid-answer distribution."""
    counts = Counter(categories)
    full = empirical_entropy(counts)
    if full is None:
        raise ValueError("Answer entropy requires at least one sample")
    for failure in failures:
        counts.pop(failure, None)
    return AnswerEntropy(full, empirical_entropy(counts), counts.total())


def classify_reward_group(
    rewards: Sequence[float], *, skipped_zero_var: bool
) -> RewardGroup:
    """Describe a fixed group using the trainer's zero-variance decision."""
    if len(rewards) < 2 or any(not 0 <= reward <= 1 for reward in rewards):
        raise ValueError("A group requires at least two rewards in [0, 1]")
    if not skipped_zero_var:
        return "nonzero_variance"
    if all(reward == 1.0 for reward in rewards):
        return "all_correct"
    if all(reward == 0.0 for reward in rewards):
        return "all_incorrect"
    return "constant_partial"
