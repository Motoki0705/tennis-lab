import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.evaluation.ball3d.coverage import (
    BallSamples,
    TimedBall,
    compare_ball,
    sample_ball,
    span_coverage,
    summarize_ball_coverage,
    summarize_span_coverage,
)


def _samples(
    x: list[float], observed: list[bool], available: list[bool] | None = None
) -> BallSamples:
    positions: NDArray[np.float32] = np.zeros((len(x), 3), np.float32)
    positions[:, 0] = x
    return BallSamples(
        positions,
        np.array(observed, dtype=bool),
        np.array(observed if available is None else available, dtype=bool),
    )


def test_ball_samples_use_half_open_donor_intervals_and_half_frame_distance() -> None:
    first = TimedBall(
        10.0,
        11.0,
        4.0,
        _samples([1, 2, 3, 4], [True, False, False, True], [True, True, False, True]),
    )
    second = TimedBall(11.25, 11.75, 4.0, _samples([5, 6], [True, True]))
    result = sample_ball(
        [second, first],
        np.array(
            [9.99, 10.08, 10.28, 10.52, 10.875, 10.90, 11, 11.24, 11.25, 11.51, 11.75]
        ),
    )
    np.testing.assert_array_equal(
        result.positions[:, 0], [0, 1, 2, 0, 4, 0, 0, 0, 5, 6, 0]
    )
    np.testing.assert_array_equal(result.observed, [0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0])
    np.testing.assert_array_equal(result.available, [0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0])


def test_ball_samples_reject_overlapping_times_and_observed_missing_points() -> None:
    source = TimedBall(5, 6, 1, _samples([1], [True]))
    with pytest.raises(ValueError, match="overlap"):
        sample_ball([source, source], np.array([5.0]))
    with pytest.raises(ValueError, match="Observed samples"):
        _samples([1], [True], [False])


def test_ball_recall_pools_the_reference_frames_and_uses_only_paired_positions() -> (
    None
):
    target = _samples([1, 10, 25, 40], [True, True, True, False])
    candidate = _samples(
        [3, 14, 25, 100], [True, False, False, True], [True, True, False, True]
    )
    other = _samples([0], [True])
    report = summarize_ball_coverage(
        [compare_ball(candidate, target), compare_ball(other, other)]
    )
    assert report == {
        "frames": 5,
        "reference_frames": 4,
        "observed": {
            "frames": 3,
            "recalled_frames": 2,
            "recall": 0.5,
            "position_error_median_m": 1.0,
            "position_error_p90_m": 1.8,
        },
        "available": {
            "frames": 4,
            "recalled_frames": 3,
            "recall": 0.75,
            "position_error_median_m": 2.0,
            "position_error_p90_m": 3.6,
        },
    }


def test_continuity_counts_edge_gaps_and_each_reference_span_independently() -> None:
    mask = np.array([True, False, False, True, False, True, True])
    report = summarize_span_coverage(
        [span_coverage(mask, 1, 5), span_coverage(mask, 5, 7)]
    )
    assert report == {
        "spans": 2,
        "frames": 6,
        "observed_frames": 3,
        "observed_rate": 0.5,
        "continuous_spans": 1,
        "continuous_rate": 0.5,
        "longest_gap_frames": 2,
    }
    assert summarize_span_coverage([])["continuous_rate"] is None
