"""Times between two frames of the same player. Gaps stay gaps."""

import numpy as np
import pytest

from src.tasks.mono_scene_fm.multiview.players import at_instants, whole_shifts


def test_whole_shift_is_the_nearest_frame_and_drift_is_refused() -> None:
    t = np.arange(50.0)
    assert whole_shifts(np.stack([t, t + 1.4, t - 0.6])).tolist() == [0, 1, -1]
    with pytest.raises(ValueError, match="drift"):
        whole_shifts(np.stack([t, t * 1.04]))


def test_values_between_frames_need_the_player_in_both() -> None:
    rows = np.array([2, -1, 0, 1])  # detector rows, in another order than time
    values = np.array([[10.0, 0], [30, 8], [50, 1]], np.float32)
    time = np.array([-0.5, 0, 0.5, 1.5, 2.25, 3, 3.5])
    found, valid = at_instants(rows, values, time)
    assert valid.tolist() == [False, True, False, False, True, True, False]
    assert found[valid].tolist() == [[50, 1], [15, 2], [30, 8]]
    assert not found[~valid].any()
