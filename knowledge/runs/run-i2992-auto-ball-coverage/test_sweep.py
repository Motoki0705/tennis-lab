from dataclasses import replace

import numpy as np
import pytest
from candidate_tracks import BASELINE, SINGLES, fill_short_gaps, use_relaxed_pairs
from numpy.typing import NDArray
from src.tennis_scene.evaluation.ball3d.coverage import BallSamples
from sweep import combine, eligibility, rank

from src.utils.geometry.triangulation import TriangulatedPoints


def test_pair_rescue_preserves_strict_solutions_and_requires_two_relaxed_inliers() -> (
    None
):
    def track(x: list[int], mask: list[bool], counts: list[int]) -> TriangulatedPoints:
        xyz: NDArray[np.float32] = np.zeros((len(x), 3), np.float32)
        xyz[:, 0] = x
        return TriangulatedPoints(
            xyz,
            np.array(mask),
            np.zeros(len(x), np.uint8),
            np.arange(4)[:, None] < np.array(counts),
            np.zeros((4, len(x)), np.float32),
        )

    normal = track([2, 0, 0, 0], [True, False, False, False], [3, 0, 0, 0])
    loose = track([6, 7, 8, 0], [True, True, True, False], [4, 2, 3, 0])
    paired = use_relaxed_pairs(normal, loose)
    np.testing.assert_array_equal(paired.positions[:, 0], [2, 7, 0, 0])
    np.testing.assert_array_equal(paired.inliers.sum(0), [3, 2, 0, 0])


def test_short_gap_requires_support_and_keeps_estimates_out_of_observations() -> None:
    xyz: NDArray[np.float32] = np.zeros((9, 3), np.float32)
    xyz[:, 0] = np.arange(9) * 0.1
    xyz[:, 1:] = (3.0, 1.5)
    observed = np.array([True, True, True, False, False, True, True, True, True])
    original = BallSamples(np.where(observed[:, None], xyz, 0), observed, observed)

    fill = fill_short_gaps(original, fps=60.0, max_frames=3, contact_frames=())
    np.testing.assert_array_equal(fill.observed, observed)
    np.testing.assert_array_equal(fill.available, np.ones(9, bool))
    np.testing.assert_allclose(fill.positions[3:5], xyz[3:5])

    held = fill_short_gaps(original, fps=60.0, max_frames=3, contact_frames=(1,))
    np.testing.assert_array_equal(held.available, observed)
    held = fill_short_gaps(original, fps=60.0, max_frames=1, contact_frames=())
    np.testing.assert_array_equal(held.available, observed)
    proposal = xyz.copy()
    proposal[3, 1] = -3.0
    held = fill_short_gaps(
        original, fps=60.0, max_frames=3, contact_frames=(), proposal=proposal
    )
    np.testing.assert_array_equal(held.available, observed)


def test_rank_honors_false_confirmation_limit_and_registered_ties() -> None:
    def result(
        correct: int, false_rate: float | None, span: float = 0.1, matched: int = 5
    ) -> dict:
        return {
            "train_val": {
                "rules": {
                    "terminal_and_winner": {
                        "correct": correct,
                        "false_confirmed_rate": false_rate,
                    },
                    "attempts": {"matched": matched},
                },
                "serve_continuity": {"landing": {"continuous_rate": span}},
            }
        }

    reference, baseline = result(12, 0.0), result(1, 0.0)
    usable, excess = result(3, 0.10), result(4, 0.11)
    assert eligibility(usable, baseline, reference) == "eligible"
    assert eligibility(excess, baseline, reference) == "false_confirmation_over_limit"
    assert eligibility(baseline, baseline, reference) == "no_correct_count_gain"
    assert (
        eligibility(usable, baseline, result(12, None))
        == "no_scored_decisions_for_constraint"
    )
    assert rank(usable, SINGLES["score-035"], 1) > rank(usable, SINGLES["score-020"], 2)
    assert rank(result(3, 0.10, span=0.2), SINGLES["score-020"], 2) > rank(
        usable, SINGLES["score-035"], 1
    )
    assert combine(SINGLES["score-035"], SINGLES["gate-off"]) == replace(
        BASELINE, score=0.35, gate=False
    )
    with pytest.raises(ValueError, match="distinct"):
        combine(SINGLES["score-035"], SINGLES["score-020"])
