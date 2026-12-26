"""Boxes for the frames in which one camera alone gives none of a player."""

from dataclasses import replace

import numpy as np
import pytest

from src.tasks.mono_scene_fm.multiview.fill_boxes import (
    RULE,
    around,
    between,
    box_around,
    draw,
    fitted,
    known,
)
from tests.unit.tasks.mono_scene_fm.multiview.test_filling import (
    NO_SHIFT,
    everybody,
    views_of,
)
from tests.unit.tasks.mono_scene_fm.multiview.test_handedness import (
    TIMES,
    cameras,
    observed,
    player,
)

LOST = np.arange(10, 15)


def walking(speed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[time,17,3] and [view,time,17,3] of a player moved by ``speed`` [time] along x."""
    body = np.repeat(player(0.1)[None], TIMES, 0)
    body[..., 0] += speed[:, None]
    points = observed(player(0.1))
    for v, camera in enumerate(cameras()):
        points[v, ..., :2] = camera.project(body.reshape(-1, 3))[0].reshape(-1, 17, 2)
    return body, points


def lost_in_cam1() -> np.ndarray:
    chosen = everybody()
    chosen[0, 1, LOST] = -1
    return chosen


def test_the_box_follows_the_player_that_the_other_views_see() -> None:
    # To the side and back while cam1 sees nobody. The times around the gap alone would
    # leave the box where the player stood.
    aside: np.ndarray = np.zeros(TIMES)
    aside[LOST] = [0.15, 0.25, 0.3, 0.25, 0.15]
    _, points = walking(aside)
    found = draw(views_of(points), lost_in_cam1(), NO_SHIFT, RULE)
    assert found["player"].tolist() == [0] * 5 and found["view"].tolist() == [1] * 5
    assert found["frame"].tolist() == LOST.tolist()
    assert found["reference_views"].tolist() == [[True, False, True]] * 5
    assert found["reference_frames"].tolist() == [[9, 15]] * 5
    exact = box_around(points[1, LOST, :, :2], RULE)
    still = box_around(points[1, :1, :, :2], RULE)
    off = np.abs(found["boxes"] - exact).max(1)
    assert (off < 0.25 * np.abs(still - exact).max(1)).all()


def test_the_view_itself_never_takes_part() -> None:
    _, points = walking(np.zeros(TIMES))
    spoiled = points.copy()
    spoiled[1, LOST, :, :2] += 200
    a, b = (
        draw(views_of(p), lost_in_cam1(), NO_SHIFT, RULE)["boxes"]
        for p in (points, spoiled)
    )
    assert np.array_equal(a, b)


def test_frames_are_counted_on_the_clock_of_the_view() -> None:
    _, points = walking(np.zeros(TIMES))
    shift = np.repeat([[0], [2], [0]], TIMES, 1)
    found = draw(views_of(points), lost_in_cam1(), shift, RULE)
    assert found["frame"].tolist() == LOST.tolist()
    assert found["reference_frames"].tolist() == [[7, 13]] * 5


def test_a_player_outside_the_picture_gets_no_box() -> None:
    _, points = walking(np.zeros(TIMES))
    views = views_of(points)
    camera = views.cameras[1]
    K = camera.intrinsic.copy()
    K[0, 2] -= 1500
    aside = replace(camera, intrinsic=K)
    for frame in range(TIMES):
        points[1, frame, :, 0] -= 1500
    views = replace(
        views_of(points), cameras=(views.cameras[0], aside, views.cameras[2])
    )
    assert (points[1, 0, [5, 6, 11, 12], 0] < 0).all()
    assert not len(draw(views, lost_in_cam1(), NO_SHIFT, RULE)["frame"])


def test_the_prior_holds_only_what_no_view_shows() -> None:
    body, points = walking(np.zeros(TIMES))
    prior = body + [0.3, 0, 0]
    seen: np.ndarray = np.ones((3, TIMES, 17), bool)
    seen[:, :, 9] = False
    sigma: np.ndarray = np.full(TIMES, 0.8)
    found = fitted(cameras(), points, seen, prior, sigma, RULE)
    assert np.array_equal(found[:, 9], prior[:, 9])
    others = np.delete(np.arange(17), 9)
    assert np.linalg.norm(found - body, axis=-1)[:, others].max() < 0.03


def test_the_body_of_the_used_times_reaches_over_the_others() -> None:
    body: np.ndarray = np.zeros((5, 2, 3))
    body[:, 0] = np.arange(5)[:, None]
    body[2, 0] = 99  # not used
    body[:, 1] = np.nan
    used = np.array([False, True, False, True, False])
    found = between(body, used)
    assert found[:, 0, 0].tolist() == [1, 1, 2, 3, 3]
    assert np.isnan(found[:, 1]).all()
    assert around(used).tolist() == [[-1, 1], [1, 1], [1, 3], [3, 3], [3, -1]]
    assert (around(np.zeros(5, bool)) == -1).all()


def test_known_detections_come_from_every_view() -> None:
    views = views_of(observed(player(0.1)))
    found = known(views, 4)
    assert set(found["known_view"].tolist()) == {0, 1, 2}
    for view, frame, box, points in zip(*found.values(), strict=True):
        # One detection per frame: the row is the frame.
        assert box == pytest.approx(views.detections[view].boxes_xyxy[frame])
        assert np.array_equal(points, views.poses[view].keypoints[frame])
