"""Times between two frames of the same player. Gaps stay gaps."""

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from src.submodules.models.gvhmr.onnx_export import ROTARY_MAX_FRAMES
from src.submodules.vendor.gvhmr.network.rotary_embedding import ROPE
from src.tasks.mono_scene_fm.multiview.filling import together
from src.tasks.mono_scene_fm.multiview.players import (
    MAX_FRAMES,
    at_instants,
    by_owner,
    on_own_clocks,
    on_own_frames,
    same_players,
    whole_shifts,
)


def test_whole_shift_is_the_nearest_frame_and_drift_is_refused() -> None:
    t = np.arange(50.0)
    shift = whole_shifts(np.stack([t, t + 1.4, t - 0.6]))
    assert shift.tolist() == [[0] * 50, [1] * 50, [-1] * 50]
    with pytest.raises(ValueError, match="drift"):
        whole_shifts(np.stack([t, t * 1.04]))


def test_a_clip_may_be_as_long_as_gvhmr_has_positions() -> None:
    assert MAX_FRAMES == ROTARY_MAX_FRAMES == ROPE(8).max_seq_len


def test_values_between_frames_need_the_player_in_both() -> None:
    rows = np.array([2, -1, 0, 1])  # detector rows, in another order than time
    values = np.array([[10.0, 0], [30, 8], [50, 1]], np.float32)
    time = np.array([-0.5, 0, 0.5, 1.5, 2.25, 3, 3.5])
    found, valid = at_instants(rows, values, time)
    assert valid.tolist() == [False, True, False, False, True, True, False]
    assert found[valid].tolist() == [[50, 1], [15, 2], [30, 8]]
    assert not found[~valid].any()


def test_a_repeated_picture_begins_another_shift() -> None:
    t = np.arange(20.0)
    line = t + 0.4
    # The own frame 9 repeats 8, so everything after it comes a frame later.
    shift = whole_shifts(np.stack([t, line + (line > 8)]))
    assert shift[1].tolist() == [0] * 8 + [1] * 12
    marked: np.ndarray = np.zeros((1, 20), bool)
    marked[0, [7, 8]] = True
    own = on_own_clocks(marked, shift)
    assert np.flatnonzero(own[0, 0]).tolist() == [7, 8]
    # Nobody reads the frame 8 of the second view. It is like the one after it.
    assert np.flatnonzero(own[0, 1]).tolist() == [7, 8, 9]
    back = np.concatenate([np.zeros(10), -np.ones(10)])
    with pytest.raises(ValueError, match="drift"):
        whole_shifts(np.stack([t, t + back]))


def test_players_of_one_side_keep_their_places_between_two_matches() -> None:
    like = np.arange(4 * 2 * 5).reshape(4, 2, 5)
    like[0, 0, :3] = -1
    other = like[[1, 0, 2, 3]].copy()
    other[0, 1] = -1  # the second match lost some of them
    assert same_players(other, like, (2, 2)) == [1, 0, 2, 3]
    assert same_players(np.full((2, 2, 5), -1), like[:2], (1, 1)) == [0, 1]
    with pytest.raises(ValueError, match="told apart"):
        same_players(np.full((4, 2, 5), -1), like, (2, 2))


def test_a_detection_that_both_passes_dispute_is_found() -> None:
    # Two players in every frame of two views. Row 2t is of player 0, 2t+1 of player 1.
    owners = [np.tile([0, 1], 40)] * 2
    frame = np.arange(40)
    rows = np.stack([[2 * frame + 1] * 2, [2 * frame] * 2])
    order, taken = by_owner(cast(Any, SimpleNamespace(source_rows=rows)), owners)
    assert order == [1, 0] and not taken.any()
    rows[0, 1, 7], rows[1, 1, 7] = 14, -1  # player 1 got the detection of player 0
    order, taken = by_owner(cast(Any, SimpleNamespace(source_rows=rows)), owners)
    assert order == [1, 0] and np.argwhere(taken).tolist() == [[0, 1, 7]]
    own = on_own_frames(taken, np.stack([frame, frame - 0.4]))
    assert np.argwhere(own).tolist() == [[0, 1, 6], [0, 1, 7]]
    rows[:, :, 30:] = rows[::-1, :, 30:]  # two players were exchanged
    with pytest.raises(ValueError, match="passes disagree"):
        by_owner(cast(Any, SimpleNamespace(source_rows=rows)), owners)


def test_a_detection_is_not_given_to_two_players() -> None:
    first = np.array([[[3, -1]], [[-1, -1]]])
    second = np.array([[[4, 7]], [[3, 8]]])
    assert together(first, second).tolist() == [[[3, 7]], [[-1, 8]]]
