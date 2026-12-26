"""Teachers of one view: its own instants, near and far, and the empty slots."""

import numpy as np
import pytest

from src.tasks.mono_scene_fm.multiview.teacher import (
    ball_arrays,
    between,
    in_slots,
    play_intervals,
    player_arrays,
    rotations_between,
)
from src.tasks.mono_scene_fm.training.data import check_teacher

TIME = np.array([0.5, 1.0, 2.5, 4.25])  # cam0 frames


def placed() -> dict[str, np.ndarray]:
    """[-Y, +Y] players in six frames of cam0. The second is lost at frame 3."""
    t = np.arange(6)
    position: np.ndarray = np.zeros((2, 6, 3), np.float32)
    position[0] = np.stack([1 + t, np.full(6, -11), np.full(6, 0.9)], 1)
    position[1] = np.stack([-2 - t, np.full(6, 12), np.full(6, 1.0)], 1)
    valid: np.ndarray = np.ones((2, 6), bool)
    valid[1, 3] = False
    position[1, 3] = np.nan
    joints = np.repeat(position[:, :, None], 17, 2)
    return dict(
        position=position,
        yaw=np.zeros((2, 6), np.float32),
        global_orient=np.zeros((2, 6, 3), np.float32),
        body_pose=np.zeros((2, 6, 63), np.float32),
        betas=np.stack([np.full(10, 0.1), np.full(10, 0.2)]).astype(np.float32),
        scale=np.array([0.95, 1.05], np.float32),
        valid=valid,
        position_valid=valid.copy(),
        off_hips=np.zeros((2, 6), bool),
        joints=joints,
        joint_valid=np.repeat(valid[:, :, None], 17, 2),
        body_camera=np.array([1, 2], np.int8),
    )


def test_interpolation_ignores_invalid_values_and_turns_the_short_way() -> None:
    value = np.array([[0.0], [np.nan], [4], [8]], np.float32)
    valid = np.array([True, False, True, True])
    found, ok = between(value, np.array([0, 0.5, 1.5, 2.25, 3, 3.5]), valid)
    assert ok.tolist() == [True, False, False, True, True, False]
    assert found[:, 0].tolist() == [0, 0, 0, 5, 8, 0]

    def about_z(degrees: float) -> np.ndarray:
        c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
        turn: np.ndarray = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)
        return turn

    turns = np.stack([about_z(170), about_z(-150)])[:, None]
    found, _ = rotations_between(turns, np.array([0.25]), np.ones(2, bool))
    assert found[0, 0] == pytest.approx(about_z(180), abs=1e-6)


def test_near_player_comes_first_and_missing_times_have_no_weight() -> None:
    front = player_arrays(placed(), TIME, camera=1, half_turn=False)
    assert front["player_position"][:, 0, 0] == pytest.approx([1.5, 2, 3.5, 5.25])
    # Frame 2.5 of the far player needs frame 3.
    assert front["player_weight"].tolist() == [[1, 1], [1, 1], [1, 0], [1, 1]]
    assert front["player_kp_3d_vis"][:, 1, 0].tolist() == [True, True, False, True]
    assert np.isfinite(front["player_position"]).all()
    assert front["body_camera_matches"].tolist() == [True, False]
    # From behind the +Y baseline the other player is near, and X and Y change sign.
    back = player_arrays(placed(), TIME, camera=2, half_turn=True)
    assert back["player_position"][1] == pytest.approx(
        np.array([[3, -12, 1], [-2, 11, 0.9]])
    )
    assert back["scale"] == pytest.approx([1.05, 0.95])
    assert back["body_camera"].tolist() == [2, 1]
    assert back["body_camera_matches"].tolist() == [True, False]


def test_a_position_without_a_body_has_its_own_weight() -> None:
    data = placed()
    data["position"][1, 3] = [-5, 12, 1.0]
    data["position_valid"][1, 3] = True
    found = player_arrays(data, TIME, camera=1, half_turn=False)
    assert found["player_weight"].tolist() == [[1, 1], [1, 1], [1, 0], [1, 1]]
    assert found["player_pelvis_weight"].tolist() == [[1, 1]] * 4
    assert np.argwhere(found["player_position_smoothed"]).tolist() == [[2, 1]]
    # Frame 2.5 lies between a body and a position without one.
    assert found["player_position"][2, 1] == pytest.approx([-4.5, 12, 1])
    assert not found["player_kp_3d_vis"][2, 1].any()
    data["position_valid"][0, 1] = False
    with pytest.raises(ValueError, match="without a position"):
        player_arrays(data, TIME, camera=1, half_turn=False)


def test_a_time_off_the_hips_has_no_weight_at_all() -> None:
    data = placed()
    data["off_hips"][0, 1] = True
    found = player_arrays(data, TIME, camera=1, half_turn=False)
    # Both frame 0.5 and frame 1 read it.
    for name in ("player_weight", "player_pelvis_weight"):
        assert found[name].tolist() == [[0, 1], [0, 1], [1, 0], [1, 1]]
    assert not found["player_kp_3d_vis"][:2, 0].any()
    assert not found["player_position_smoothed"].any()


def test_the_weight_of_the_position_covers_every_body() -> None:
    ball = dict(xyz=np.ones((4, 3)), valid=np.ones(4, bool))
    points = [dict(release=dict(frame=0), end_frame=9)]
    teacher = dict(
        frame=np.arange(4),
        **ball_arrays(ball, points, TIME, False),
        **player_arrays(placed(), TIME, 0, half_turn=False),
    )
    full = in_slots(teacher, (True, False, False, True))
    row = dict(clip="c", camera="cam0", frames=4)
    record = dict(valid_players=7, ball_frames=4)
    table = dict(frame=np.arange(4))
    check_teacher(full, table, row, record)
    full["player_pelvis_weight"][2, 3] = 1  # more positions than bodies
    full["player_position_smoothed"][2, 3] = True
    check_teacher(full, table, row, record)
    full["player_position_smoothed"][2, 3] = False  # no body, and not said
    with pytest.raises(ValueError):
        check_teacher(full, table, row, record)
    full["player_position_smoothed"][2, 3] = True
    full["player_pelvis_weight"][0, 0] = 0
    with pytest.raises(ValueError):
        check_teacher(full, table, row, record)


def test_ball_counts_only_inside_a_point_and_where_it_was_reconstructed() -> None:
    points = [
        dict(release=dict(frame=1), end_frame=2),
        dict(release=dict(frame=None), end_frame=3),  # unknown start: not used
        dict(release=dict(frame=4), end_frame=9),
    ]
    assert play_intervals(points).tolist() == [[1, 2], [4, 9]]
    ball = dict(
        xyz=np.array([[1.0, 2, 3], [4, 5, 6], [7, 8, 9], [np.nan] * 3]),
        valid=np.array([True, True, True, False]),
    )
    found = ball_arrays(ball, points, TIME, half_turn=True)
    # 0.5 is before the toss, 2.5 between two points, 4.25 has no 3D ball.
    assert found["ball_weight"].tolist() == [0, 1, 0, 0]
    assert found["ball_in_play"].tolist() == [False, True, False, True]
    assert found["ball_3d"].tolist() == [[-1, -2, 3], [-4, -5, 6], [-7, -8, 9], [0] * 3]
    with pytest.raises(ValueError, match="before its release"):
        play_intervals([dict(release=dict(frame=5), end_frame=4)])


@pytest.mark.parametrize("camera", ["cam0", "cam1", "cam2"])
def test_empty_slots_hold_a_valid_body_of_no_weight(camera: str) -> None:
    index = int(camera[-1])
    ball = dict(xyz=np.ones((4, 3)), valid=np.ones(4, bool))
    teacher = dict(
        frame=np.arange(4),
        **ball_arrays(ball, [dict(release=dict(frame=0), end_frame=9)], TIME, False),
        **player_arrays(placed(), TIME, index, half_turn=index == 2),
    )
    full = in_slots(teacher, (False, True, True, False))
    assert full["player_weight"].sum(0).tolist() == (
        [0, 4, 3, 0] if index < 2 else [0, 3, 4, 0]
    )
    assert full["player_position"][:, 1] == pytest.approx(
        teacher["player_position"][:, 0]
    )
    assert full["root_6d"][0, 0].tolist() == [1, 0, 0, 0, 1, 0]
    assert not full["body_camera_matches"][[0, 3]].any()
    row = dict(clip="c", camera=camera, frames=4)
    record = dict(valid_players=7, ball_frames=4)
    check_teacher(full, dict(frame=np.arange(4)), row, record)
    with pytest.raises(ValueError, match="one occupied slot per side"):
        in_slots(teacher, (True, True, False, False))


def test_a_player_that_was_never_placed_keeps_weight_zero() -> None:
    data = placed()
    data["valid"][0] = data["position_valid"][0] = False
    found = player_arrays(data, TIME, camera=0, half_turn=False)
    assert not found["player_weight"][:, 0].any()
    assert not found["player_pelvis_weight"][:, 0].any()
    assert found["root_6d"][2, 0].tolist() == [1, 0, 0, 0, 1, 0]
