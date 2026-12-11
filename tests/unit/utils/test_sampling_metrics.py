from math import log

import pytest

from src.tasks.event_vlm.rl.grpo import compute_group_advantages
from src.utils.sampling_metrics import (
    answer_entropy,
    classify_reward_group,
    compute_pass_at_k,
    cover_at_tau,
)


def test_pass_at_k_and_cover_on_known_counts() -> None:
    # Five of the six unordered pairs from two correct and two wrong contain a hit.
    assert compute_pass_at_k(4, 2, 2) == pytest.approx(5 / 6)
    assert compute_pass_at_k(128, 1, 64) == 0.5
    assert compute_pass_at_k(64, 0, 64) == 0
    assert compute_pass_at_k(64, 1, 64) == 1
    assert compute_pass_at_k(64, 64, 1) == 1
    assert cover_at_tau([0, 1, 2, 4], 4, 0.25) == 0.75
    assert cover_at_tau([0, 1, 2, 4], 4, 0.25001) == 0.5
    assert cover_at_tau([0, 1, 64], 64, 1 / 64) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        compute_pass_at_k(8, 1, 64)


def test_empirical_entropy_and_valid_only_denominator() -> None:
    failures = frozenset({"malformed"})
    mixed = answer_entropy(["a", "b", "malformed", "malformed"], failures=failures)
    assert mixed.all_nats == pytest.approx(1.5 * log(2))
    assert mixed.valid_nats == pytest.approx(log(2))
    assert mixed.valid_count == 2
    fixed = answer_entropy(["a"] * 4, failures=failures)
    assert fixed.all_nats == fixed.valid_nats == 0
    missing = answer_entropy(["malformed"] * 4, failures=failures)
    assert missing.all_nats == 0
    assert missing.valid_nats is None
    assert missing.valid_count == 0


@pytest.mark.parametrize(
    ("rewards", "expected"),
    [
        ([1.0] * 8, "all_correct"),
        ([0.0] * 8, "all_incorrect"),
        ([0.5] * 8, "constant_partial"),
        ([0.0, 1.0] * 4, "nonzero_variance"),
        ([0.2, 0.200001] * 4, "constant_partial"),
        ([0.2, 0.200003] * 4, "nonzero_variance"),
    ],
)
def test_group_classification_uses_grpo_skip(
    rewards: list[float], expected: str
) -> None:
    _, _, _, skipped = compute_group_advantages(rewards, zero_var_eps=1e-6)
    assert classify_reward_group(rewards, skipped_zero_var=skipped) == expected
