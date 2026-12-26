"""Hand-computable scenes for the numbers without a 3D teacher."""

from __future__ import annotations

import numpy as np
import pytest

from src.tasks.mono_scene_fm.evaluation.body import Motion
from src.tasks.mono_scene_fm.video.evaluate import (
    Seen,
    free_fall,
    leftover,
    measure,
    on_plane,
    planted,
    project,
    spread,
)
from src.utils.geometry.triangulation import PinholeCamera

FRAMES = 20


def camera() -> PinholeCamera:
    """30 m behind the net, 10 m high, looking down by atan(1/3)."""
    down = np.arctan2(10, 30)
    c, s = np.cos(down), np.sin(down)
    R = np.array([[1.0, 0, 0], [0, -s, -c], [0, c, -s]])
    K = np.array([[1000.0, 0, 384], [0, 1000.0, 224], [0, 0, 1]])
    return PinholeCamera("cam0", K, R, -R @ np.array([0.0, -30.0, 10.0]))


def scene() -> tuple[Motion, Seen]:
    """A near and a far player, standing, and a ball in free fall. No error."""
    view = camera()
    coco = np.zeros((FRAMES, 4, 17, 3))
    coco[:, 0, :, 1], coco[:, 2, :, 1] = -10, 12
    coco[..., 2] = np.linspace(1.7, 0.4, 17)
    coco[:, :, 15:, 2] = 0.10
    coco[:, :, 15, 0], coco[:, :, 16, 0] = -0.2, 0.2
    t = np.arange(FRAMES) / 30
    path = np.stack([t, 10 * t, 3 - 4.9 * t**2], -1)
    joints = np.ones((FRAMES, 4, 17, 4))
    joints[..., :2] = project(view, coco)
    joints[:, [1, 3]] = 0
    detected = np.ones((FRAMES, 4))
    detected[:, :2] = project(view, path)
    motion = Motion(path, coco[:, :, 0], np.zeros(1), np.zeros(1), coco)
    use: np.ndarray = np.ones(FRAMES, bool)
    balls = dict(i935=detected, a1024=detected.copy())
    return motion, Seen(view, joints, balls, (True, False, True, False), use)


def test_a_perfect_scene_has_no_gap_and_falls_with_gravity() -> None:
    motion, seen = scene()
    result, times = measure(motion, seen, hits=[])
    for side in ("near", "far"):
        (row,) = result[side]
        assert row["position_m"]["p90"] < 1e-9 and row["pose_px"]["mean"] < 1e-9
        assert row["planted_m"]["count"] == 2 * (FRAMES - 6)
        assert row["below_floor"] == 0 and row["pelvis_accel_mm"] == 0
        assert row["ankle_m"]["median"] == pytest.approx(0.10)
        assert times[side][0]["distance"].shape == (FRAMES,)
    assert result["ball"]["fall"]["median"] == pytest.approx(-9.8)
    assert result["ball"]["fall"]["near_gravity"] == 1
    assert result["ball"]["projection_px"]["i935"]["mean"] < 1e-9
    assert result["ball"]["jumps"] == 0


def test_depth_and_sideways_gaps_have_their_signs_and_sides() -> None:
    motion, seen = scene()
    motion.coco[:, 2, :, 1] += 0.5  # far player pushed away from the camera
    motion.coco[:, 0, :, 0] += 0.3  # near player pushed to the right
    motion.coco[:, 0, 15:, 2] = -0.02
    result, _ = measure(motion, seen)
    (far,), (near,) = result["far"], result["near"]
    assert far["depth_m"] == pytest.approx(0.5, abs=1e-3)
    assert far["across_m"] == pytest.approx(0, abs=1e-9)
    assert near["across_m"] == pytest.approx(0.3, abs=1e-3)
    assert near["below_floor"] == 1 and far["below_floor"] == 0
    assert near["pose_share"] == pytest.approx(
        near["pose_px"]["mean"] / near["body_px"]
    )


def test_missing_and_hidden_times_are_left_out() -> None:
    motion, seen = scene()
    seen.joints[4, 0, 15, 3] = 0
    seen.use[10:] = False
    seen.balls["a1024"][3, 3] = 0
    motion.ball[10:] = 99
    result, times = measure(motion, seen, bounces=[3, 6])
    (near,) = result["near"]
    assert near["position_m"]["count"] == 9  # both feet, times 0 to 9 without 4
    assert near["pose_px"]["count"] == 10 * 12 - 1
    assert result["ball"]["projection_px"]["a1024"]["count"] == 9
    assert result["ball"]["jumps"] == 0  # the last used triple ends at time 9
    assert result["ball"]["bounce"]["seen"] == 1
    assert "fall" not in result["ball"]
    # Time 6: the ray through the ball reaches the floor behind it.
    mark = times["ball"]["bounces"][1]
    guide = on_plane(seen.camera, seen.balls["a1024"][6, :2], 0.033)
    np.testing.assert_allclose(mark[1:3], guide)
    assert mark[6] == pytest.approx(np.linalg.norm(motion.ball[6, :2] - guide))
    assert mark[7] == pytest.approx(motion.ball[8, 2])


def test_a_foot_is_planted_only_while_every_neighbour_is_still() -> None:
    ankles = np.ones((15, 2, 4))
    ankles[7:, 0, 0] += 3.1  # a step of the first foot, limit 3 px
    ankles[2, 1, 3] = 0
    found = planted(ankles, 100.0)
    np.testing.assert_array_equal(np.flatnonzero(found[:, 0]), [3, 10, 11])
    np.testing.assert_array_equal(np.flatnonzero(found[:, 1]), np.arange(6, 12))


def test_leftover_noise_is_the_share_of_each_axis() -> None:
    noise = np.random.default_rng(0).normal(size=(400, 3)) * [2, 7, 1]
    t = np.arange(400)[:, None] / 30
    smooth = np.sin(t * [1, 2, 3])
    found = leftover(smooth + noise * [0.2, 0.1, 0.0], noise)
    np.testing.assert_allclose(found["share"], [0.2, 0.1, 0], atol=2e-3)
    assert min(found["correlation"][:2]) > 0.99 and abs(found["correlation"][2]) < 0.1


def test_breaks_cut_the_fall_and_seeds_give_the_spread() -> None:
    path = np.zeros((20, 3))
    use: np.ndarray = np.ones(20, bool)
    assert free_fall(path, [9], use)["count"] == 14 - 7
    assert free_fall(path, list(range(20)), use) == dict(count=0)
    use[15:] = False
    assert free_fall(path, [9], use)["count"] == 14 - 7 - 4
    seeds = np.zeros((2, 5, 3))
    seeds[1, :, 1] = 2
    assert spread(seeds)["median"] == pytest.approx(np.sqrt(2))
