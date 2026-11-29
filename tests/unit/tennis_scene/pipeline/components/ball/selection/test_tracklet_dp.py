from dataclasses import replace

import numpy as np

from src.tennis_scene.pipeline.components.ball.selection.contracts import (
    SelectionReason,
)
from src.tennis_scene.pipeline.components.ball.selection.tracklet_dp import (
    select_tracklet_dp,
)
from tests.support.tennis_scene.ball_selection import (
    selector_config,
    synthetic_candidates,
)

SIZE = (640, 480)


def test_tracklets_reselect_through_consecutive_false_positives() -> None:
    frames = np.arange(42)
    xy = np.zeros((len(frames), 8, 2))
    scores = np.zeros((len(frames), 8))
    trajectory = np.column_stack((30 + 3 * frames, 120 + 2 * frames))
    xy[:, 0] = trajectory
    scores[:, 0] = .9
    xy[12:20, 0] = np.column_stack((350 + 2 * frames, 360 - frames))[12:20]
    scores[12:20, 0] = .99
    xy[12:20, 1] = trajectory[12:20]
    scores[12:20, 1] = .72
    config = selector_config("tracklet_dp", 8).tracklet_dp
    table = synthetic_candidates(xy, scores)
    result = select_tracklet_dp(table, frames / 60, SIZE, config)
    expected = np.zeros_like(frames)
    expected[12:20] = 1
    np.testing.assert_array_equal(result.indices, expected)
    np.testing.assert_array_equal(table.uv_px[frames, result.indices], trajectory)
    assert SelectionReason.TRACKLET_REACQUIRED not in result.reason


def test_direction_change_edge_keeps_the_supported_bounce() -> None:
    frames = np.arange(42)
    xy = np.zeros((len(frames), 8, 2))
    xy[:, 0] = np.column_stack((30 + 2 * frames, 300 - 11 * abs(frames - 20)))
    scores = np.zeros((len(frames), 8))
    scores[:, 0] = .92
    table = synthetic_candidates(xy, scores)
    config = selector_config("tracklet_dp", 8).tracklet_dp
    on = select_tracklet_dp(table, frames / 60, SIZE, config)
    off = select_tracklet_dp(table, frames / 60, SIZE, replace(config, enable_turns=False))
    assert (on.indices == 0).all()
    assert np.flatnonzero(on.reason == SelectionReason.TRACKLET_TURN).tolist() in ([20], [21])
    assert np.flatnonzero(off.indices < 0).tolist() == [20]
    assert off.reason[20:22].tolist() == [SelectionReason.TRACKLET_NULL, SelectionReason.TRACKLET_REACQUIRED]
    assert on.track_start is not None and off.track_start is not None
    assert np.flatnonzero(on.track_start).tolist() == [0]
    assert np.flatnonzero(off.track_start).tolist() == [0, 21]


def test_null_links_obey_both_time_and_frame_bounds() -> None:
    times = np.arange(54, dtype=np.float64) / 60
    times[38:] += .4  # A physical gap even though only one frame is missing here.
    xy = np.column_stack((40 + 180 * times, 70 + 120 * times))[:, None]
    scores = np.full((len(times), 1), .9)
    scores[10] = scores[22:29] = scores[37] = 0
    table = synthetic_candidates(xy, scores)
    config = selector_config("tracklet_dp", 1).tracklet_dp
    result = select_tracklet_dp(table, times, SIZE, config)
    np.testing.assert_array_equal(result.indices >= 0, scores[:, 0] > 0)
    assert np.flatnonzero(result.reason == SelectionReason.TRACKLET_GAP).tolist() == [11]
    assert np.flatnonzero(result.reason == SelectionReason.TRACKLET_REACQUIRED).tolist() == [29, 38]
    assert result.track_start is not None
    assert np.flatnonzero(result.track_start).tolist() == [0, 29, 38]


def test_pruning_bounds_and_counts_on_dense_eligible_tracks() -> None:
    frames = np.arange(30)
    x, y = np.broadcast_arrays(30 + 2 * frames[:, None], 70 + 2 * np.arange(8)[None])
    xy = np.stack((x, y), axis=-1)
    scores = np.broadcast_to(.97 - .01 * np.arange(8), (len(frames), 8))
    config = replace(selector_config("tracklet_dp", 8).tracklet_dp, beam_width=4,
                     max_tracklets_per_span=2, max_transitions_per_tracklet=1)
    result = select_tracklet_dp(synthetic_candidates(xy, scores), frames / 60, SIZE, config)
    counts = result.search
    assert counts is not None
    assert counts.beam_pruned > 0 and counts.tracklets_pruned > 0 and counts.transitions_pruned > 0
    spans = config.max_tracklet_points - 4 + 1
    assert counts.max_tracklets_at_end == spans * config.max_tracklets_per_span
    assert counts.max_transitions_at_tracklet == 1
    assert counts.tracklets_retained <= len(frames) * counts.max_tracklets_at_end
    assert counts.transition_pairs <= counts.tracklets_retained * (1 + config.max_gap_frames) * counts.max_tracklets_at_end
    assert counts.transitions_retained <= counts.tracklets_retained * config.max_transitions_per_tracklet
    assert (counts.transition_motion_rejected + counts.transitions_pruned + counts.transitions_retained
            == counts.transition_pairs)
