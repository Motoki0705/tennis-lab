"""What the tables of E035 add: measures in the image, views to show, and their text."""

from dataclasses import replace

import numpy as np
import pytest

from src.tasks.mono_scene_fm.evaluation.body import Motion
from src.tasks.mono_scene_fm.evaluation.metrics import shake
from src.tasks.mono_scene_fm.selfcorrect.config import load
from src.tasks.mono_scene_fm.selfcorrect.score import SHOWN
from src.tasks.mono_scene_fm.selfcorrect.summary import dropped, number, shown, swaps
from src.tasks.mono_scene_fm.selfcorrect.tables import (
    AGREE,
    REFERENCE_NOTE,
    against_the_job,
    counts,
    finished,
    in_the_image,
    to_show,
)
from src.utils.io import save_json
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
    e.teacher["player_pelvis_weight"] = np.ones((FRAMES, 4), np.float32)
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
    found, _ = in_the_image(e, truth, moved(replace(truth, ball=ball), [0, 0, 0.03]))
    assert found == pytest.approx(
        dict(
            ball_px=0.02 * FOCAL / DEPTH,
            smpl22_px=0.03 * FOCAL / DEPTH,
            shake_px=0,
            shake_teacher_px=0,
        ),
        abs=1e-9,
    )


def row(prediction, e, name="run", stage="raw"):
    _, kept = in_the_image(e, still(), prediction)
    return dict(condition=name, stage=stage, **kept)


def test_a_point_behind_the_camera_is_counted_since_it_has_no_error():
    valid: np.ndarray = np.ones((FRAMES, 4), bool)
    valid[0] = False
    e = view(valid)
    e.teacher["player_pelvis_weight"][0, 3] = 0  # neither a pose nor a place
    ball = still().ball
    ball[[2, 5, 6]] -= [0, 2 * DEPTH, 0]  # the first one has no label
    behind = np.zeros((FRAMES, 4, 1))
    behind[[0, 7], 1] = 1  # the first one has no pose
    bad = moved(replace(still(), ball=ball), behind * [0, -2 * DEPTH, 0])
    metrics, _ = in_the_image(e, still(), bad)
    # The rest of the points are right, so the error in px does not show the bad ones.
    assert metrics["ball_px"] == pytest.approx(0, abs=1e-9)
    assert metrics["smpl22_px"] == pytest.approx(0, abs=1e-9)

    # Two views of one run, and another run that has none.
    rows = [row(bad, e), row(still(), e), row(still(), e, "other", "post2")]
    found = counts(rows, "run")
    assert found["pelvis_times"] == dict(posed=2 * 32, only_located=2 * 3)
    assert found["projected"] == {
        "run": dict(
            ball=dict(points=16, behind=2, teacher_behind=0, behind_fraction=2 / 16),
            pelvis=dict(points=64, behind=1, teacher_behind=0, behind_fraction=1 / 64),
            smpl22=dict(
                points=64 * 22, behind=22, teacher_behind=0, behind_fraction=1 / 64
            ),
        ),
        "other after post2": dict(
            ball=dict(points=8, behind=0, teacher_behind=0, behind_fraction=0),
            pelvis=dict(points=32, behind=0, teacher_behind=0, behind_fraction=0),
            smpl22=dict(points=32 * 22, behind=0, teacher_behind=0, behind_fraction=0),
        ),
    }
    text = "\n".join(dropped(found["projected"], ["run", "other after post2"]))
    assert "| run | 2 / 16（12%） | 1 / 64（1.6%） | 22 / 1,408（1.6%） |" in text
    assert "**外した点があるので、run の px は実際より良く見える。**" in text
    clean = "\n".join(dropped(found["projected"], ["other after post2"]))
    assert "0 / 32 |" in clean and "良く見える" not in clean and "教師" not in clean


def test_a_teacher_behind_the_camera_is_not_blamed_on_the_prediction():
    ball = still().ball
    ball[3] -= [0, 2 * DEPTH, 0]
    truth = replace(still(), ball=ball)
    _, kept = in_the_image(view(), truth, truth)
    assert kept["projected"]["ball"] == dict(points=8, behind=0, teacher_behind=1)
    found = counts([dict(condition="run", stage="raw", **kept)], "run")
    text = "\n".join(dropped(found["projected"], ["run"]))
    assert "どの条件でも外した数: 球 1、骨盤 0、22関節 0。" in text
    assert "良く見える" not in text


def means(value):
    return {metric: dict(mean=value) for metric in SHOWN}


def test_the_errors_have_to_be_those_that_the_job_found() -> None:
    names, parts = ("run", "steps-1"), ("match_001", "match_006")
    sets = {p: dict(scores={n: means(2.0) for n in names}) for p in parts}
    errors: dict[str, dict[str, dict[str, float | None]]] = {
        n: {p: dict.fromkeys(SHOWN, 2.0) for p in parts} for n in names
    }
    assert against_the_job(sets, errors)["compared"] == 2 * 2 * 6
    errors["steps-1"]["match_006"]["ball_px"] = 2.0 * (1 + 0.9 * AGREE)
    sets["match_001"]["scores"]["run"]["mpjpe_mm"]["mean"] = None
    errors["run"]["match_001"]["mpjpe_mm"] = None  # no label for either
    largest = against_the_job(sets, errors)["largest"]
    assert largest.pop("relative") == pytest.approx(0.9 * AGREE, rel=1e-3)
    assert largest == dict(run="steps-1", set="match_006", metric="ball_px")
    for wrong in (2.0 * (1 + 1.1 * AGREE), None, float("nan"), 0.0):
        errors["steps-1"]["match_006"]["ball_px"] = wrong
        with pytest.raises(ValueError, match="'steps-1', 'set': 'match_006'"):
            against_the_job(sets, errors)
    del errors["steps-1"]["match_006"]
    with pytest.raises(KeyError, match="match_006"):
        against_the_job(sets, errors)


def test_a_finished_output_serves_only_the_files_that_made_it(tmp_path):
    output, made = tmp_path / "out", dict(smoke=False, sha={"a.npz": "1"}, runs=("x",))
    assert not finished(output, "tables.json", made)
    output.mkdir()
    with pytest.raises(FileNotFoundError):  # not one of ours
        finished(output, "tables.json", made)
    save_json(made | dict(sets={}), output / "tables.json")
    assert finished(output, "tables.json", made)
    with pytest.raises(ValueError, match="with other sha$"):
        finished(output, "tables.json", made | dict(sha={"a.npz": "2"}))
    with pytest.raises(ValueError, match="with other smoke, code$"):
        finished(output, "tables.json", made | dict(smoke=True, code="3"))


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
