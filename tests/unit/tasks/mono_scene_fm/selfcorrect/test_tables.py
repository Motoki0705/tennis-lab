"""What the tables of E035 add: measures in the image, views to show, and their text."""

from dataclasses import replace

import numpy as np
import pytest

from src.tasks.mono_scene_fm.evaluation.body import Motion
from src.tasks.mono_scene_fm.selfcorrect.config import load
from src.tasks.mono_scene_fm.selfcorrect.summary import number, shown, swaps
from src.tasks.mono_scene_fm.selfcorrect.tables import (
    REFERENCE_NOTE,
    in_the_image,
    shake,
    to_show,
)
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


def scored(errors, name="run"):
    """One row of the scores for each ball error. The other errors run against it."""
    return [
        dict(
            condition=name,
            clip=f"clip_{i:03}",
            camera="cam0",
            metrics=dict(
                ball_m=error, pelvis_m=None if error is None else -error, mpjpe_mm=1.0
            ),
            worst=dict.fromkeys(("ball_m", "pelvis_m", "mpjpe_mm"), []),
        )
        for i, error in enumerate(errors)
    ]


@pytest.mark.parametrize(
    ("views", "ranks"),
    [
        (0, []),
        (1, [1]),
        (2, [1, 2]),
        (3, [1, 2, 3]),
        (4, [1, 2, 3, 4]),
        (44, [1, 2, 3, 23, 44]),  # as E035.md says
        (111, [1, 2, 3, 56, 111]),
    ],
)
def test_the_views_to_show_are_the_worst_the_middle_and_the_best(views, ranks):
    errors = np.random.default_rng(0).permutation(views).astype(float)
    rows = scored(errors) + scored(np.arange(200.0) + 1000, "another")
    found = to_show(rows, "run")
    assert [v["rank"] for v in found["ball_m"]] == ranks
    assert [v["error"] for v in found["ball_m"]] == [views - r for r in ranks]
    assert [v["error"] for v in found["pelvis_m"]] == [1.0 - r for r in ranks]
    for view in found["ball_m"]:
        assert view["of"] == views
        assert errors[int(view["clip"].removeprefix("clip_"))] == view["error"]
    # Equal errors keep the order of the versions.
    assert [v["clip"] for v in found["mpjpe_mm"]] == [f"clip_{r - 1:03}" for r in ranks]


def test_a_view_without_a_label_is_not_ranked():
    found = to_show(scored([None, 3.0, None, 5.0, 4.0]), "run")["ball_m"]
    assert [(v["rank"], v["of"], v["clip"]) for v in found] == [
        (1, 3, "clip_003"),
        (2, 3, "clip_004"),
        (3, 3, "clip_001"),
    ]


def test_a_shown_view_says_what_it_stands_for_and_where_to_look():
    times = [dict(time=45, error=2.0, frame=90), dict(time=0, error=1.5, frame=0)]
    view = dict(clip="c", camera="cam1", error=1.25, times=times, of=44)
    found = {r: shown("ball_m", view | dict(rank=r)) for r in (1, 3, 23, 44)}
    assert found[3] == [
        "球 m",
        "3 / 44（失敗例）",
        "c-cam1",
        "1.250",
        "1.50（2.000）、0.00（1.500）",
    ]
    names = [found[r][1] for r in (1, 23, 44)]
    assert names == ["1 / 44（失敗例）", "23 / 44（中央）", "44 / 44（最小）"]


def test_a_number_shows_its_interval_and_the_clips_it_misses():
    cell = dict(mean=0.5, ci95=[0.25, 1.0], rallies=11)
    assert number(cell, 2, 11) == "0.50 [0.25, 1.00]"
    assert number(cell, 2, 37) == "0.50 [0.25, 1.00]（11本）"
    gain = dict(mean=-0.5, ci95=[-1.0, 0.25], rallies=11)
    assert number(gain, 2, 11, sign=True) == "-0.50 [-1.00, +0.25]"
    assert number(dict(mean=None, ci95=None, rallies=0), 2, 11) == "–"
    # ``names`` counts a swap for both partners.
    names = dict(doubles=44, changes_inside=6.0, views_with_changes_inside=2)
    assert swaps(names) == ["3", "2 / 44"]
    assert swaps(names | dict(doubles=0)) == ["–", "–"]


def test_the_note_on_the_earlier_runs_has_the_number_of_updates():
    assert f"約{load().total / 640:.0f}回" in REFERENCE_NOTE
