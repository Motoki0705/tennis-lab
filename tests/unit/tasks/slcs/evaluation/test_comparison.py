"""Comparison masks and metric denominators without persisted bundles."""

import numpy as np
import pytest

from src.tasks.slcs.evaluation.comparison import _summarize, _validate_arrays
from src.utils.schema.court import COURT_COORD_SCALE_XYZ


def _window() -> dict[str, np.ndarray]:
    # Two real frames and one padded frame. The two weights are deliberately unequal.
    positions: np.ndarray = np.zeros((1, 1, 3, 3), dtype=np.float32)
    positions[0, 0, :, 0] = np.array([2, 8, 100]) / COURT_COORD_SCALE_XYZ[0]
    rotation: np.ndarray = np.zeros((1, 1, 3, 2), dtype=np.float32)
    rotation[..., 0] = 1
    return {
        "scene_ids": np.array(["s"]),
        "video_ids": np.array(["v"]),
        "clip_ids": np.array(["c"]),
        "camera_ids": np.array(["a"]),
        "window_start": np.array([0]),
        "window_length": np.array([2]),
        "frame_idx": np.array([[0, 1, -1]]),
        "padding_mask": np.array([[False, False, True]]),
        "player_mask": np.array([[[True, True, False]]]),
        "player_weight": np.array([[[.2, .8, 0]]], dtype=np.float32),
        "ball_mask": np.zeros((1, 3), dtype=bool),
        "ball_weight": np.zeros((1, 3), dtype=np.float32),
        "target_player_position": np.zeros_like(positions),
        "target_player_rotation": rotation,
        "pred_player_position": positions,
        "pred_player_rotation": rotation.copy(),
        "target_ball_position": np.zeros_like(positions[:, 0]),
        "pred_ball_position": positions[:, 0],
    }


def test_comparison_uses_unweighted_valid_frames_and_no_empty_score() -> None:
    arrays = _window()
    _validate_arrays(arrays)
    row = _summarize(arrays, np.array([True]))
    assert row["player_position_error_m"] == pytest.approx(5.0)
    assert row["player_valid_count"] == 2
    assert row["player_valid_weight_sum"] == pytest.approx(1.0)
    assert row["ball_position_error_m"] is None
    assert row["ball_valid_weight_mean"] is None


def test_comparison_rejects_weight_for_a_masked_target() -> None:
    arrays = _window()
    arrays["ball_weight"][0, 0] = .1
    with pytest.raises(ValueError, match="Invalid target weights"):
        _validate_arrays(arrays)
