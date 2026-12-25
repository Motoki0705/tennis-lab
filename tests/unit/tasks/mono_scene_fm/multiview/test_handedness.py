"""Left and right joints named the wrong way round in some of three views."""

import numpy as np
import pytest

from src.tasks.mono_scene_fm.multiview.handedness import (
    OTHER,
    TORSO,
    Decision,
    SideOn,
    decide,
    every_frame,
    side_on,
    without_sides,
)
from src.tasks.mono_scene_fm.multiview.rectify import level
from src.utils.geometry.triangulation import PinholeCamera

TIMES = 30


def cameras() -> tuple[PinholeCamera, ...]:
    """Two far behind the other base line, one close behind the player."""
    result = []
    for name, centre, turn in (
        ("cam0", (8.7, -18.6, 2.8), (-31.5, 9)),
        ("cam1", (-6.9, -18.6, 2.9), (21, 8)),
        ("cam2", (0.5, 19.2, 2.7), (180, 6)),
    ):
        R = level(*turn)
        K = np.array([[1050.0, 0, 960], [0, 1050, 540], [0, 0, 1]])
        result.append(PinholeCamera(name, K, R, -R @ np.array(centre)))
    return tuple(result)


def player(bend_m: float) -> np.ndarray:
    """[17,3] at the far base line, facing the net (-Y), so that left is +X."""
    xyz = np.zeros((17, 3))
    xyz[:, 0] = np.where(np.arange(17) % 2, 1, -1)
    xyz[0, 0] = 0
    for left, half, height in (
        (1, 0.03, 1.6), (3, 0.07, 1.6), (5, 0.16, 1.4), (7, 0.24, 1.1),
        (9, 0.26, 0.9), (11, 0.11, 0.9), (13, 0.12, 0.5), (15, 0.13, 0.1),
    ):  # fmt: skip
        xyz[left : left + 2, 0] *= half
        xyz[left : left + 2, 2] = height
    xyz[0, 2] = 1.6
    xyz[13:15, 1] = -bend_m
    xyz[:, 1] += 12.5
    return xyz


def observed(xyz: np.ndarray) -> np.ndarray:
    """[view,TIMES,17,3] of a player who stands still."""
    views = []
    for camera in cameras():
        uv, front = camera.project(xyz)
        assert front.all()
        views.append(np.repeat(np.c_[uv, np.full(17, 0.9)][None], TIMES, 0))
    result: np.ndarray = np.stack(views)
    return result


def along_the_base_line() -> np.ndarray:
    """[17,3] facing +X: cam1 sees the player exactly from the side."""
    xyz = player(0.1) - [0, 12.5, 0]
    xyz[:, :2] = np.stack([-xyz[:, 1], xyz[:, 0]], 1)
    result: np.ndarray = xyz + [0, 12.5, 0]
    return result


def run(
    wrong: np.ndarray,
    *,
    bend_m: float = 0.1,
    present: np.ndarray | None = None,
    shoulders_only: slice = slice(0),
) -> Decision:
    """``wrong`` [view,time]: the names are exchanged there."""
    xyz = np.repeat(player(bend_m)[None], TIMES, 0)
    views = []
    for camera, exchanged in zip(cameras(), wrong, strict=True):
        uv, front = camera.project(xyz.reshape(-1, 3))
        assert front.all()
        points = np.c_[uv, np.full(len(uv), 0.9)].reshape(TIMES, 17, 3)
        points[exchanged] = points[exchanged][:, OTHER]
        if camera.camera_id == "cam1":
            points[shoulders_only] = points[shoulders_only][
                :, [*range(5), 6, 5, *range(7, 17)]
            ]
        views.append(points)
    if present is None:
        present = np.ones(wrong.shape, bool)
    return decide(cameras(), np.stack(views), present)


@pytest.mark.parametrize("views", [(), (0,), (1,), (2,), (0, 1)])
def test_the_wrong_views_are_found_for_the_whole_clip(views: tuple[int, ...]) -> None:
    # Two wrong views outvote the right one. Knees and picture size do not follow them.
    wrong: np.ndarray = np.zeros((3, TIMES), bool)
    wrong[list(views)] = True
    decision = run(wrong)
    assert np.array_equal(decision.exchange, wrong)
    assert not decision.undecided.any()


def test_frames_around_carry_a_time_that_alone_would_be_named_the_other_way() -> None:
    # All three views are wrong at once: they agree perfectly, and only time tells.
    wrong: np.ndarray = np.zeros((3, TIMES), bool)
    wrong[:, 10:14] = True
    assert np.array_equal(run(wrong, bend_m=0).exchange, wrong)


def test_a_view_that_mixes_both_names_leaves_the_teacher_for_that_time() -> None:
    # Its shoulders are wrong and its hips right: neither answer fits.
    decision = run(np.zeros((3, TIMES), bool), shoulders_only=slice(10, 14))
    assert np.flatnonzero(decision.undecided).tolist() == [10, 11, 12, 13]


def test_times_without_all_the_views_leave_the_teacher() -> None:
    wrong: np.ndarray = np.zeros((3, TIMES), bool)
    wrong[0] = True
    present = np.ones(wrong.shape, bool)
    present[2, 8:12] = False
    present[:, 20] = False
    decision = run(wrong, present=present)
    lost = [8, 9, 10, 11, 20]
    assert np.flatnonzero(decision.undecided).tolist() == lost
    # The times around the gaps are still decided.
    kept = np.setdiff1d(np.arange(TIMES), lost)
    assert np.array_equal(decision.exchange[:, kept], wrong[:, kept])


def test_the_one_view_from_the_side_is_found_and_only_where_it_may_be() -> None:
    points = observed(along_the_base_line())
    decision = decide(cameras(), points, np.ones((3, TIMES), bool))
    # The player stands still, so that only the two ends lack frames that decide.
    ends = [0, TIMES - 1]
    assert np.flatnonzero(decision.undecided).tolist() == ends
    # Both answers of cam1 fit, and the bodies are 19 degrees apart.
    assert np.flatnonzero(decision.doubtful == 1).tolist() == ends
    assert decision.turn_deg[ends] == pytest.approx(19, abs=1)
    view, unknown = side_on(decision, points, (0, 1))
    assert np.array_equal(view, decision.doubtful) and not unknown.any()
    for views, rule in (
        ((0,), SideOn()),  # cam1 may not lose its sides
        ((0, 1), SideOn(turn_deg=18)),
        ((0, 1), SideOn(gap=0.05)),
    ):
        view, unknown = side_on(decision, points, views, rule)
        assert (view == -1).all() and not unknown.any()


def test_joints_far_apart_in_the_side_view_do_not_share_a_middle() -> None:
    points = observed(along_the_base_line())
    # A lunge: the ankles are 0.8 torso heights apart there, the rest stays narrow.
    points[1, :, 15, 0] += 0.8 * np.ptp(points[1, 0, [5, 11], 1])
    decision = decide(cameras(), points, np.ones((3, TIMES), bool))
    view, unknown = side_on(decision, points, (0, 1))
    assert view[0] == view[-1] == 1
    assert np.flatnonzero(unknown[0]).tolist() == [15, 16]
    assert not unknown[view < 0].any()


def test_a_decided_or_incomplete_time_has_no_doubtful_view() -> None:
    right = run(np.zeros((3, TIMES), bool))
    assert (right.doubtful == -1).all() and not right.turn_deg.any()
    points = observed(along_the_base_line())
    present: np.ndarray = np.ones((3, TIMES), bool)
    present[2, 0] = False
    found = decide(cameras(), points, present)
    assert found.undecided[0] and found.doubtful[[0, -1]].tolist() == [-1, 1]


def test_a_picture_without_sides_keeps_the_middle_and_the_weaker_score() -> None:
    points: np.ndarray = observed(player(0.1))[0].astype(np.float32)
    points[:, 9, 2], points[:, 10, 2] = 0.3, 0.8
    found = without_sides(points)
    assert np.array_equal(found, found[:, OTHER])
    assert found[0, 9, :2] == pytest.approx(points[0, [9, 10], :2].mean(0))
    assert found[0, [9, 10], 2] == pytest.approx(0.3)
    assert np.array_equal(found[:, 0], points[:, 0])


def test_names_are_exchanged_in_pairs() -> None:
    assert np.array_equal(OTHER[OTHER], np.arange(17))
    assert OTHER[list(TORSO)].tolist() == [6, 5, 12, 11]


def test_only_the_matching_box_fills_the_frame_between_two_choices() -> None:
    frame = np.array([0, 2, 4, 6])
    # Frames 0..6 hold 1, 2, 1, 1, 1, 1, 1 detections.
    offsets = np.array([0, 1, 3, 4, 5, 6, 7, 8])
    boxes = np.array([[10.0 + i, 0, 30 + i, 50] for i in range(8)], np.float32)
    boxes[1] += 100  # Another person stands first in frame 1.
    boxes[4] += 100  # Nobody else in frame 3.
    found = every_frame(np.array([0, 3, 5, -1]), frame, offsets, boxes)
    assert found.tolist() == [0, 2, 3, -1, 5, -1, -1]
