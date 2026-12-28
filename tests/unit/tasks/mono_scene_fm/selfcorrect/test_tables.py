"""The measures in the image that the tables of E035 add."""

from dataclasses import replace

import numpy as np
import pytest

from src.tasks.mono_scene_fm.evaluation.body import Motion
from src.tasks.mono_scene_fm.selfcorrect.tables import in_the_image, shake
from tests.support.tasks.mono_scene_fm.selfcorrect import CENTRE, K, example

FRAMES, DEPTH, FOCAL = 9, 12.0, K[0, 0]
AHEAD = CENTRE + [0, DEPTH, 0]  # the camera looks along +Y


def still():
    """Four players in one plane before the camera, all joints at the pelvis."""
    pelvis = np.tile(AHEAD, (FRAMES, 4, 1)) + np.arange(4)[None, :, None] * [0.5, 0, 0]
    return Motion(
        ball=np.tile(AHEAD, (FRAMES, 1)),
        pelvis=pelvis,
        rotation=np.tile(np.eye(3), (FRAMES, 4, 1, 1)),
        relative=np.zeros((FRAMES, 4, 22, 3)),
        coco=np.zeros((FRAMES, 4, 17, 3)),
    )


def moved(motion, by):
    return replace(motion, pelvis=motion.pelvis + by)


def view(valid=None):
    e = example(FRAMES)
    e.teacher["player_smpl_valid"] = (
        np.ones((FRAMES, 4), bool) if valid is None else valid
    )
    e.teacher["ball_weight"] = np.arange(FRAMES) != 2
    return e


def test_only_what_bends_the_path_in_the_image_is_shake():
    e, times = view(), np.arange(FRAMES)[:, None, None]
    valid = e.teacher["player_smpl_valid"]
    steady = moved(still(), times * [0.1, 0, 0.02])
    assert shake(e, steady, valid) == pytest.approx(0, abs=1e-9)
    # Left and right in turn: the second difference is four times the way.
    trembling = moved(steady, (-1.0) ** times * [0.01, 0, 0])
    assert shake(e, trembling, valid) == pytest.approx(4 * 0.01 * FOCAL / DEPTH)


def test_times_without_a_pose_or_behind_the_camera_do_not_count():
    times = np.arange(FRAMES)[:, None, None]
    valid: np.ndarray = np.ones((FRAMES, 4), bool)
    valid[4, 0] = False
    e = view(valid)
    # One jump of one player at the time without a pose, and one player behind.
    jump = np.zeros((FRAMES, 4, 1))
    jump[4, 0] = 1
    motion = moved(still(), jump * [0.3, 0, 0])
    assert shake(e, motion, valid) == pytest.approx(0, abs=1e-9)
    behind = np.array([0, 0, 0, 1.0])[None, :, None] * [0, -2 * DEPTH, 0]
    shaken = moved(motion, behind * (1 + 0.1 * (-1.0) ** times))
    assert shake(e, shaken, valid) == pytest.approx(0, abs=1e-9)
    assert shake(e, motion, np.zeros_like(valid)) is None


def test_errors_are_those_of_the_projections_at_scored_times():
    e, truth = view(), still()
    ball = truth.ball + [0.02, 0, 0]
    ball[2] += [5, 0, 0]  # the teacher has no ball there
    found = in_the_image(e, truth, moved(replace(truth, ball=ball), [0, 0, 0.03]))
    assert found == pytest.approx(
        dict(
            ball_px=0.02 * FOCAL / DEPTH,
            smpl22_px=0.03 * FOCAL / DEPTH,
            shake_px=0,
            shake_teacher_px=0,
        ),
        abs=1e-9,
    )
