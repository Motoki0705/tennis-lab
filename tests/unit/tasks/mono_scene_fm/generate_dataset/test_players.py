"""Non-symmetric slots, interpolation, and the court/body rotation distinction."""

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.tasks.mono_scene_fm.generate_dataset.players import (
    fill_motion,
    player_arrays,
    slot_order,
)
from src.tasks.mono_scene_fm.generate_dataset.scene import Scene
from src.tasks.mono_scene_fm.generate_dataset.source import Clip


def test_first_common_sample_orders_teammates_and_majority_survives_crossing() -> None:
    positions: np.ndarray = np.zeros((4, 3, 3), np.float32)
    positions[..., 0] = [[-5, 3, -1], [2, 1, 1], [3, -2, 3], [1, 3, 3]]
    positions[..., 1] = [[-2, -2, 1], [1, 1, 1], [-4, -4, -4], [4, 4, 4]]
    valid: np.ndarray = np.ones((4, 3), bool)
    valid[2, 0] = False
    np.testing.assert_array_equal(slot_order(positions, valid), [2, 0, 3, 1])
    np.testing.assert_array_equal(slot_order(-positions, valid), [1, 3, 0, 2])
    positions[0, :, 1] = 1
    with pytest.raises(ValueError, match="two players"):
        slot_order(positions, valid)
    valid[0] = False
    with pytest.raises(ValueError, match="1 players without valid"):
        slot_order(positions, valid)


def test_teammates_require_common_valid_time_and_distinct_x() -> None:
    positions: np.ndarray = np.zeros((4, 2, 3), np.float32)
    positions[..., 1] = np.array([-2, -2, 4, 4])[:, None]
    valid: np.ndarray = np.ones((4, 2), bool)
    with pytest.raises(ValueError, match="Ambiguous"):
        slot_order(positions, valid)
    valid[0, 0] = valid[1, 1] = False
    with pytest.raises(ValueError, match="jointly"):
        slot_order(positions, valid)


def test_slerp_crosses_pi_by_the_short_arc_and_holds_both_edges() -> None:
    valid = np.array([False, True, False, True, False])
    p: np.ndarray = np.full((5, 3), np.nan, np.float32)
    p[valid] = [[2, -4, 6], [8, 2, -2]]
    r: np.ndarray = np.full((5, 1, 3, 3), np.nan, np.float32)
    r[valid, 0] = Rotation.from_euler("z", [[170], [-170]], degrees=True).as_matrix()
    filled, matrices = fill_motion(p, r, valid)
    np.testing.assert_allclose(filled[[0, 2, 4]], [[2, -4, 6], [5, -1, 2], [8, 2, -2]])
    np.testing.assert_allclose(matrices[2, 0], np.diag([-1, -1, 1]), atol=1e-6)
    np.testing.assert_allclose(matrices[[0, 4]], r[valid])
    one = valid.copy()
    one[1] = False
    np.testing.assert_allclose(fill_motion(p, r, one)[0], np.tile(p[3], (5, 1)))


def test_camera_turn_applies_to_root_only_and_holes_keep_zero_weight() -> None:
    p: np.ndarray = np.zeros((4, 3, 3), np.float32)
    p[..., 0] = np.array([-3, 3, -2, 2])[:, None]
    p[..., 1] = np.array([-8, -6, 6, 8])[:, None]
    valid: np.ndarray = np.ones((4, 3), bool)
    valid[3, 1] = False
    p[3, 1] = np.nan
    pose: np.ndarray = np.zeros((4, 3, 63), np.float32)
    pose[3, :, 2] = np.pi / 2
    yaw: np.ndarray = np.zeros((4, 3), np.float32)
    yaw[3] = np.pi / 2
    compensation = np.zeros_like(p)
    compensation[3, :, 0] = np.pi / 2
    arrays = dict(
        player_position=p,
        player_smpl_valid=valid,
        smpl_body_pose=pose,
        player_yaw=yaw,
        smpl_global_orient=compensation,
        player_track_ids=np.array([3, 9, 1, 8], np.int32),
        smpl_betas=np.zeros((4, 10), np.float32),
        player_kp_3d=np.zeros((4, 3, 17, 3), np.float32),
        player_kp_3d_vis=np.ones((4, 3, 17), bool),
    )
    scene = Scene(
        Clip("clip_000", "train", Path("."), {}, {}, 3, {}),
        arrays,
        (),
        np.array([0, 1, 3, 2], np.int8),
        np.ones(4, np.float32),
        {},
    )
    target = player_arrays(scene, np.arange(3, dtype=np.int32), 2, True)
    np.testing.assert_array_equal(target["player_track_ids"], [8, 1, 9, 3])
    np.testing.assert_allclose(target["player_position"][1, 0], [-2, -8, 0])
    np.testing.assert_allclose(target["root_6d"][1, 0], [0, 1, 0, -1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(
        target["body_6d"][1, 0, 0], [0, -1, 0, 1, 0, 0], atol=1e-6
    )
    np.testing.assert_array_equal(target["player_weight"][:, 0], [1, 0, 1])
    np.testing.assert_array_equal(
        target["body_camera_matches"], [True, False, False, False]
    )
