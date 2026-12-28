"""Which times two teachers share, and what fills the others."""

import numpy as np
import pytest

from src.tasks.mono_scene_fm.generate_dataset.common import (
    pair_teachers,
    support,
    without_support,
)

F = 6
WEIGHTS = ("ball_weight", "player_weight", "player_pelvis_weight")
MASKS = ("player_smpl_valid", "player_position_smoothed", "player_kp_3d_vis")


def about_z(degrees: float) -> list[float]:
    """The first two rows of a turn about Z."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return [c, -s, 0, s, c, 0]


def teacher(x: float) -> dict[str, np.ndarray]:
    """Valid everywhere. ``x`` tells the values of the two teachers apart."""
    t: np.ndarray = np.arange(F, dtype=np.float32)
    position: np.ndarray = np.zeros((F, 4, 3), np.float32)
    position[..., 0] = x + t[:, None] + 10 * np.arange(4)
    ball: np.ndarray = np.zeros((F, 3), np.float32)
    ball[:, 0] = x + t**2
    root = np.array([[about_z(10 * i)] * 4 for i in range(F)], np.float32)
    return dict(
        frame=np.arange(F) * 2,
        cam0_frame=np.arange(F) * 2 + 0.5,
        ball_intervals=np.array([[0, 20]], np.int32),
        event_frame=np.array([4.0]),
        event_kind=np.array(["shot"]),
        event_in_point=np.array([True]),
        ball_3d=ball,
        ball_weight=np.ones(F, np.float32),
        player_position=position,
        root_6d=root,
        body_6d=np.tile(np.array(about_z(0), np.float32), (F, 4, 21, 1)),
        smpl_betas=np.full((4, 10), x, np.float32),
        scale=np.full(4, x, np.float32),
        player_smpl_valid=np.ones((F, 4), bool),
        player_weight=np.ones((F, 4), np.float32),
        player_pelvis_weight=np.ones((F, 4), np.float32),
        player_kp_3d=np.repeat(position[:, :, None], 17, 2),
        player_kp_3d_vis=np.ones((F, 4, 17), bool),
        body_camera=np.zeros(4, np.int8),
        body_camera_matches=np.ones(4, bool),
    )


def hide(t: dict[str, np.ndarray], frame, player, *, position: bool = True) -> None:
    t["player_smpl_valid"][frame, player] = False
    t["player_weight"][frame, player] = 0
    t["player_kp_3d_vis"][frame, player] = False
    if position:
        t["player_pelvis_weight"][frame, player] = 0


def view(turn: float = 0.0) -> dict[str, np.ndarray]:
    return dict(
        frame=np.arange(F) * 2,
        half_turn=np.array(False),
        K=np.eye(3) * (1 + turn),
        R=np.eye(3),
        t=np.array([0.0, 1, 2]),
    )


def test_every_quantity_keeps_its_own_common_times() -> None:
    old, new = teacher(1), teacher(2)
    old["ball_weight"][1] = 0
    new["ball_weight"][2] = 0
    hide(old, 0, 0)
    hide(new, 3, 0, position=False)  # a place without a pose
    hide(new, 4, 1)
    # Player 4 has poses in both, but never at the same time.
    hide(old, slice(0, 3), 3, position=False)
    hide(new, slice(3, 6), 3, position=False)
    a, b, masks = pair_teachers(old, new, view(), view(0.5))
    for name in (*WEIGHTS, *MASKS):
        np.testing.assert_array_equal(a[name], b[name])
    assert a["ball_weight"].tolist() == [1, 0, 0, 1, 1, 1]
    assert a["player_pelvis_weight"].T.tolist() == [
        [0, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 0, 1],
        [1] * 6,
        [1] * 6,
    ]
    assert a["player_weight"].T.tolist() == [
        [0, 1, 1, 0, 1, 1],
        [1, 1, 1, 1, 0, 1],
        [1] * 6,
        [0] * 6,
    ]
    assert np.argwhere(a["player_position_smoothed"]).tolist() == [
        [0, 3], [1, 3], [2, 3], [3, 0], [3, 3], [4, 3], [5, 3],
    ]  # fmt: skip
    # The body needs one common pose. Without it both hold the same value.
    assert a["scale"].tolist() == [1, 1, 1, 1] and b["scale"].tolist() == [2, 2, 2, 1]
    assert a["smpl_betas"][:, 0].tolist() == [1, 1, 1, 0]
    assert b["smpl_betas"][:, 0].tolist() == [2, 2, 2, 0]
    np.testing.assert_array_equal(a["root_6d"][:, 3], b["root_6d"][:, 3])
    assert without_support(masks) == ["pose/4"]
    counts = support(old, new, masks)
    assert counts["ball"] == dict(old=5, new=5, common=4, old_only=1, new_only=1)
    assert counts["pose"]["old_only"] == [1, 1, 0, 3]
    assert counts["pelvis"]["new_only"] == [1, 0, 0, 0]
    # Each keeps its values and its camera.
    assert a["ball_3d"][3, 0] == 10 and b["ball_3d"][3, 0] == 11
    assert a["K"][0, 0] == 1 and b["K"][0, 0] == 1.5


def test_a_value_that_only_one_teacher_has_changes_nothing() -> None:
    def bundles(noise: float):
        old, new = teacher(1), teacher(2)
        old["ball_weight"][1] = 0
        new["ball_weight"][4] = 0
        hide(old, 2, 0)
        hide(new, 5, 2)
        hide(new, 1, 1, position=False)
        for t in (old, new):  # lost in one of them, whichever it is
            t["ball_3d"][[1, 4]] += noise
            for frame, player in ((2, 0), (5, 2)):
                t["player_position"][frame, player] += noise
            for frame, player in ((2, 0), (5, 2), (1, 1)):
                t["root_6d"][frame, player] = about_z(noise)
                t["player_kp_3d"][frame, player] += noise
        return pair_teachers(old, new, view(), view())[:2]

    for plain, noisy in zip(bundles(0), bundles(90), strict=True):
        assert plain.keys() == noisy.keys()
        for name in plain:
            np.testing.assert_array_equal(plain[name], noisy[name], err_msg=name)


def test_gaps_are_filled_from_the_common_times_without_a_weight() -> None:
    old, new = teacher(0), teacher(5)
    new["ball_weight"][[0, 2, 3, 5]] = 0
    hide(new, [0, 2, 3, 5], 1)
    for t in pair_teachers(old, new, view(), view())[:2]:
        x = t["ball_3d"][1, 0]  # 1 and 16 above the start of the teacher
        assert (t["ball_3d"][:, 0] - x).tolist() == [0, 0, 5, 10, 15, 15]
        assert t["ball_weight"].tolist() == [0, 1, 0, 0, 1, 0]
        assert t["player_pelvis_weight"][:, 1].tolist() == [0, 1, 0, 0, 1, 0]
        place = t["player_position"][:, 1, 0]
        assert place - place[1] == pytest.approx([0, 0, 1, 2, 3, 3])
        # 10 and 40 degrees at the known times
        turns = [about_z(d) for d in (10, 10, 20, 30, 40, 40)]
        np.testing.assert_allclose(t["root_6d"][:, 1], turns, atol=1e-6)


def test_objects_without_common_times_and_wrong_views() -> None:
    old, new = teacher(1), teacher(2)
    new["ball_weight"][:] = 0
    hide(new, slice(None), 2)
    a, b, masks = pair_teachers(old, new, view(), view())
    assert without_support(masks) == ["ball", "pelvis/3", "pose/3"]
    assert not a["ball_3d"].any() and not b["ball_3d"].any()
    for name in ("player_position", "root_6d", "body_6d"):
        np.testing.assert_array_equal(a[name][:, 2], b[name][:, 2])
    assert not a["player_position"][:, 2].any()
    with pytest.raises(ValueError, match="other side"):
        pair_teachers(old, new, view(), {**view(), "half_turn": np.array(True)})
    with pytest.raises(ValueError, match="other times"):
        pair_teachers(old, {**new, "frame": new["frame"] + 1}, view(), view())
    new["player_pelvis_weight"][1, 0] = 0  # still has a pose there
    with pytest.raises(ValueError, match="without a common pelvis"):
        pair_teachers(old, new, view(), view())
