import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.evaluation.ball3d.coverage import (
    BallSamples,
    FrameInterval,
    TimedBall,
    compare_ball,
    match_donor_frames,
    sample_ball,
    span_coverage,
    summarize_ball_coverage,
    summarize_span_coverage,
)


def test_donor_indices_preserve_input_order_and_unmatched_frames() -> None:
    late = FrameInterval(11.0, 11.5, 4.0, 2)
    early = FrameInterval(10.0, 11.0, 4.0, 4)
    sources, frames = match_donor_frames(
        [late, early], np.array([9.9, 10.125, 10.75, 10.9, 11.0, 11.25, 11.5])
    )

    np.testing.assert_array_equal(sources, [-1, 1, 1, -1, 0, 0, -1])
    np.testing.assert_array_equal(frames, [-1, 0, 3, -1, 0, 1, -1])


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


def test_half_frame_ties_select_each_earlier_frame_at_fractional_fps() -> None:
    fps = 60000 / 1001
    source = TimedBall(
        0.0,
        6 / fps,
        fps,
        _samples(
            [10, 11, 12, 13, 14, 15],
            [True, False, True, False, True, False],
            [True] * 6,
        ),
    )
    times = (np.arange(6) + 0.5) / fps

    result = sample_ball([source], times)

    np.testing.assert_array_equal(result.positions[:, 0], [10, 11, 12, 13, 14, 15])
    np.testing.assert_array_equal(result.observed, [1, 0, 1, 0, 1, 0])
    np.testing.assert_array_equal(result.available & ~result.observed, [0, 1, 0, 1, 0, 1])


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_half_frame_clock_rejects_low_precision_times(
    dtype: type[np.float16] | type[np.float32],
) -> None:
    fps = 60000 / 1001
    source = TimedBall(
        0.0, 6 / fps, fps, _samples([10, 11, 12, 13, 14, 15], [True] * 6)
    )
    times = ((np.arange(6) + 0.5) / fps).astype(dtype)

    with pytest.raises(ValueError, match="float64"):
        sample_ball([source], times)  # type: ignore[arg-type]


def test_different_reference_fps_preserves_observed_filled_and_missing_samples() -> None:
    donor_fps = 60000 / 1001
    reference_fps = 40000 / 1001
    start = -0.334
    source = TimedBall(
        start,
        start + 9 / donor_fps,
        donor_fps,
        _samples(
            [101, 113, 127, 137, 149, 163, 181, 191, 199],
            [True, False, True, False, True, False, False, False, True],
            [True, False, True, False, True, False, True, False, True],
        ),
    )
    times = (start + 0.5 / donor_fps) + np.arange(6) / reference_fps

    result = sample_ball([source], times)

    np.testing.assert_array_equal(result.positions[:, 0], [101, 127, 0, 0, 181, 199])
    np.testing.assert_array_equal(result.observed, [1, 1, 0, 0, 0, 1])
    np.testing.assert_array_equal(result.available & ~result.observed, [0, 0, 0, 0, 1, 0])


def test_touching_intervals_share_boundary_across_equivalent_frame_formulas() -> None:
    fps = 60000 / 1001
    origin = -0.334
    start = origin + 3594 / fps
    boundary = origin + 3596 / fps
    first = TimedBall(start, boundary, fps, _samples([31, 32], [True, True]))
    second = TimedBall(
        boundary, origin + 3599 / fps, fps, _samples([101, 102, 103], [True] * 3)
    )
    times = start + np.arange(5) / fps
    assert times[2] < boundary

    result = sample_ball([second, first], times)

    np.testing.assert_array_equal(result.positions[:, 0], [31, 32, 101, 102, 103])
    np.testing.assert_array_equal(result.observed, np.ones(5, dtype=bool))
    np.testing.assert_array_equal(result.available, result.observed)


def test_touching_boundary_belongs_to_later_donor_even_when_missing() -> None:
    boundary = 11.25
    first = TimedBall(
        10.0, float(np.nextafter(boundary, np.inf)), 1.0, _samples([31, 32], [True] * 2)
    )
    second = TimedBall(boundary, 12.25, 2.0, _samples([99, 101], [False, True]))
    times = np.array([boundary - 1e-7, np.nextafter(boundary, -np.inf), 11.75])

    result = sample_ball([first, second], times)

    np.testing.assert_array_equal(result.positions[:, 0], [32, 0, 101])
    np.testing.assert_array_equal(result.observed, [1, 0, 1])
    np.testing.assert_array_equal(result.available, [1, 0, 1])


def test_short_middle_interval_rejects_crossed_boundary_splits() -> None:
    middle_end = 1.0 + 0.25e-9
    first = TimedBall(0.7, 1.0, 4.0, _samples([31, 32], [True, True]))
    middle = TimedBall(1.0, middle_end, 1.0, _samples([99], [True]))
    last = TimedBall(middle_end, middle_end + 1, 1.0, _samples([101], [False]))

    # The first cut is 1.0 - 0.25 ns and the second is 1.0 - 0.75 ns.
    # This time lies between them and would be assigned to both outer donors.
    with pytest.raises(ValueError, match="boundaries"):
        sample_ball([first, middle, last], np.array([1.0 - 0.5e-9]))


def test_short_middle_interval_with_ordered_splits_keeps_one_owner() -> None:
    middle_end = 1.0 + 0.25e-9
    first = TimedBall(0.75, 1.0, 1.0, _samples([31], [True]))
    middle = TimedBall(1.0, middle_end, 1.0, _samples([99], [False]))
    last = TimedBall(middle_end, middle_end + 1, 1.0, _samples([101], [True]))
    times = np.array([0.9, 1.0 - 0.875e-9, 1.0 - 0.5e-9])

    result = sample_ball([last, middle, first], times)

    np.testing.assert_array_equal(result.positions[:, 0], [31, 0, 101])
    np.testing.assert_array_equal(result.observed, [1, 0, 1])
    np.testing.assert_array_equal(result.available, [1, 0, 1])


def test_short_middle_interval_cannot_hide_overlapping_outer_intervals() -> None:
    first = TimedBall(0.25, 1.0, 1.0, _samples([31], [True]))
    middle = TimedBall(1.0 - 0.875e-9, 1.0 - 0.75e-9, 1.0, _samples([99], [True]))
    last_start = 1.0 - 0.55e-9
    last = TimedBall(last_start, last_start + 0.25, 4.0, _samples([101], [True]))

    # The outer donors overlap by 0.55 ns, above their 0.25 ns allowance.
    with pytest.raises(ValueError, match="overlap"):
        sample_ball([first, middle, last], np.array([0.5, 1.0]))


@pytest.mark.parametrize(
    "times",
    [
        pytest.param(np.array([2, 1], dtype=np.uint64), id="unsigned-descending"),
        pytest.param(np.array([2.0, 1.0]), id="descending"),
        pytest.param(np.array([1.0, 1.0]), id="duplicate"),
        pytest.param(np.array([1.0, np.inf]), id="nonfinite"),
    ],
)
def test_ball_sampling_rejects_invalid_target_times(
    times: NDArray[np.float64] | NDArray[np.uint64],
) -> None:
    source = TimedBall(0, 4, 1, _samples([1, 2, 3, 4], [True] * 4))
    with pytest.raises(ValueError, match="Target times"):
        sample_ball([source], times)  # type: ignore[arg-type]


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
