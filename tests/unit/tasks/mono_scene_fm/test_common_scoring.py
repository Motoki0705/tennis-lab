"""The comparison of the conditions of E033, on numbers small enough to check by hand."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.ball.audit import TEACHER
from src.tasks.mono_scene_fm.ball.store import MANIFEST_SHA as BALL_SHA
from src.tasks.mono_scene_fm.evaluation import common
from src.tasks.mono_scene_fm.evaluation.body import Motion
from src.tasks.mono_scene_fm.evaluation.common import (
    CONDITIONS,
    CONTRASTS,
    GAPS,
    MAIN,
    STAGES,
    Run,
    Stores,
    collect,
    contrast,
    coverage,
    decide,
    distinct,
    gap_lengths,
    lines,
    means,
    measure,
    over_rallies,
    read_run,
    report,
    score_view,
    summed,
)
from src.tasks.mono_scene_fm.evaluation.metrics import (
    arm_motion,
    ball_velocity,
    below_floor,
)
from src.tasks.mono_scene_fm.features.inputs import INPUT_SHA
from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.skeleton.store import MANIFEST_SHA as SKELETON_SHA
from src.tasks.mono_scene_fm.training.data import COMMON_NEW, COMMON_OLD, Example

CLIPS = [f"clip_{i:03d}" for i in range(11)]
# Mean ball error of each condition, for seeds 42 and 43.
BALL = {
    "A": (1.0, 1.2),
    "A-pair": (1.0, 1.1),
    "B": (0.8, 1.0),
    "C-S": (0.7, 1.0),
    "C-M": (0.75, 0.95),
    "C": (0.6, 0.9),
}


def clip_scores(value: float, tilt: float = 0.0) -> dict[str, dict[str, float]]:
    """Clip k has ``value`` plus ``tilt`` times k - 5, so the mean is ``value``."""
    return {c: dict(ball_m=value + tilt * (k - 5)) for k, c in enumerate(CLIPS)}


def all_scores():
    return {
        c: {42: clip_scores(first), 43: clip_scores(second, 0.01)}
        for c, (first, second) in BALL.items()
    }


def test_contrasts_average_the_seeds_and_keep_their_sign() -> None:
    found = {name: contrast(all_scores(), name) for name in CONTRASTS}
    mean = {name: row["mean"]["ball_m"]["mean"] for name, row in found.items()}
    assert mean == pytest.approx(
        {
            "B minus A-pair": -0.15,
            "C minus B": -0.15,
            "C-S minus B": -0.05,
            "C-M minus B": -0.05,
            "C minus C-M": -0.10,
            "C minus C-S": -0.10,
            # Together they gain 0.15, alone 0.05 each.
            "interaction": -0.05,
            "C minus A": -0.35,
        }
    )
    by_seed = found["interaction"]["by_seed"]
    assert by_seed[42]["ball_m"]["mean"] == pytest.approx(0.6 + 0.8 - 0.75 - 0.7)
    assert by_seed[43]["ball_m"]["mean"] == pytest.approx(0.9 + 1.0 - 0.95 - 1.0)
    assert len(found["C minus B"]["mean"]["ball_m"]["clips"]) == 11


def test_missing_runs_and_values_give_no_number() -> None:
    scores = all_scores()
    del scores["C-M"][43], scores["A"]
    assert contrast(scores, "C minus C-M") == dict(missing=["C-M seed 43"])
    assert contrast(scores, "C minus A") == dict(missing=["A seed 42", "A seed 43"])
    assert "mean" in contrast(scores, "C minus B")
    assert "mean" not in means(scores)["C-M"] and "mean" in means(scores)["C"]
    # A stratum that one rally does not have at all.
    scores["B"][42][CLIPS[0]]["ball_m"] = None
    assert contrast(scores, "C minus B")["mean"]["ball_m"]["mean"] is None
    part = contrast(scores, "C minus B", over_rallies)["mean"]["ball_m"]
    assert part["rallies"] == 10 and part["mean"] == pytest.approx(-0.15)
    nothing = {c: dict(x=None) for c in CLIPS}
    assert over_rallies(nothing, nothing)["x"] == dict(
        clips={}, rallies=0, mean=None, ci95=None
    )


def main_contrast(
    ball=-0.03, seeds=(-0.02, -0.04), upper=-0.001, pelvis=0.02, mpjpe=0.5, raw=0.03
):
    """C minus B at the limit of every condition."""

    def row(value, ci=(-1.0, -0.001)):
        return dict(mean=value, ci95=list(ci))

    return dict(
        raw=dict(
            mean=dict(ball_m=row(raw), pelvis_m=row(0.0), mpjpe_mm=row(0.0)),
            by_seed={},
        ),
        post2=dict(
            mean=dict(
                ball_m=row(ball, (-1.0, upper)),
                pelvis_m=row(pelvis),
                mpjpe_mm=row(mpjpe),
            ),
            by_seed={
                s: dict(ball_m=row(x)) for s, x in zip((42, 43), seeds, strict=True)
            },
        ),
    )


@pytest.mark.parametrize(
    ("change", "failed"),
    [
        ({}, []),
        (dict(ball=-0.0299), ["ball_mean"]),
        (dict(seeds=(-0.06, 0.0)), ["ball_each_seed"]),
        (dict(upper=0.0), ["ball_upper_end"]),
        (dict(pelvis=0.0201), ["pelvis"]),
        (dict(mpjpe=0.501), ["mpjpe"]),
        (dict(raw=0.0301), ["raw_ball"]),
    ],
)
def test_every_condition_has_to_hold_to_leave_b(change, failed) -> None:
    result = decide(main_contrast(**change), main_contrast(), "confirmed")
    assert result["choice"] == ("B" if failed else "C")
    assert result["reasons"] == failed


def test_no_decision_without_every_run_and_a_confirmed_teacher() -> None:
    good = main_contrast()
    reverse = decide(good, main_contrast(ball=0.01), "confirmed")
    assert reverse["reasons"] == ["reviewed_teacher_agrees"]
    # The other values of the reviewed teacher decide nothing.
    assert decide(good, main_contrast(pelvis=9, raw=9), "confirmed")["choice"] == "C"
    missing = {stage: dict(missing=["C seed 43"]) for stage in STAGES}
    result = decide(missing, missing, "provisional")
    assert result["choice"] is None
    assert result["reasons"] == ["missing C seed 43", "the teachers are provisional"]
    assert decide(good, good, "provisional")["choice"] is None
    good = copy.deepcopy(good)
    good["post2"]["mean"]["ball_m"].update(mean=None, ci95=None)
    assert decide(good, good, "confirmed")["choice"] is None


def view_rows(better_under_old: str = "C") -> list[dict]:
    """Two views of every clip and run. Their mean is the score of the clip."""
    rows: list[dict] = []
    for name, digest in ((COMMON_NEW, "new"), (COMMON_OLD, "old")):
        for condition, values in BALL.items():
            for seed, value in zip((42, 43), values, strict=True):
                if name == COMMON_OLD and condition == better_under_old:
                    value -= 1
                for clip in CLIPS:
                    for camera, off in (("cam0", 0.1), ("cam1", -0.1)):
                        metrics = dict(ball_m=value + off, pelvis_m=0.3, mpjpe_mm=70.0)
                        rows.extend(
                            dict(
                                teacher=name,
                                teacher_sha256=digest,
                                condition=condition,
                                seed=seed,
                                stage=stage,
                                clip=clip,
                                camera=camera,
                                metrics=metrics,
                                strata={"ball_m/shot": value + off},
                            )
                            for stage in STAGES
                        )
    return rows


COVER = {
    name: [dict(clip="clip_000", groups=dict(shot=(1, 2)))]
    for name in (COMMON_NEW, COMMON_OLD)
}


def test_one_teacher_scores_every_condition() -> None:
    rows = view_rows()
    result = report(rows, COVER, "confirmed")
    assert result["scores"][COMMON_NEW]["post2"]["B"]["mean"]["ball_m"] == (
        pytest.approx(0.9)
    )
    assert result["decision"]["choice"] == "C"
    # Every line has both stages, and the output says what post2 was fitted to.
    text = lines(result)
    shown = [t for t in text if t.startswith("m001")]
    assert len(shown) == 2 * (6 * 3 + len(CONTRASTS))
    assert all("raw [" in t and "| post2 [" in t for t in shown)
    change = "[-0.15, 0.0, 0.0]"
    assert f"{COMMON_NEW} C minus B: raw {change} | post2 {change}" in text
    assert "B−A-pair" in result["notes"]["post2"] and result["notes"]["post2"] in text
    assert not result["ball_order"]["reversed"]
    result = report(view_rows("B"), COVER, "confirmed")
    assert result["decision"]["reasons"] == ["reviewed_teacher_agrees"]
    assert result["ball_order"]["reversed"]
    # A scored by the reviewed teacher beside B scored by the improved one
    mixed = [
        r
        for r in rows
        if (r["condition"] == "A") == (r["teacher"] == COMMON_OLD)
        and r["condition"] in ("A", "B")
    ]
    with pytest.raises(ValueError, match="One teacher"):
        collect(mixed, "raw", "metrics")
    with pytest.raises(ValueError, match="One teacher"):
        report([dict(r, teacher=COMMON_NEW) for r in rows], COVER, "confirmed")
    with pytest.raises(ValueError, match="scored twice"):
        collect([rows[0], rows[0]], "raw", "metrics")


def worse_in_the_left_out_view(rows: list[dict], amount: float) -> list[dict]:
    """The ball of C in clip_002-cam0. The mean of C minus B grows by amount / 22."""
    return [
        dict(r, metrics=dict(r["metrics"], ball_m=r["metrics"]["ball_m"] + amount))
        if (r["condition"], r["clip"], r["camera"]) == ("C", "clip_002", "cam0")
        else r
        for r in rows
    ]


@pytest.mark.parametrize(
    ("amount", "choice", "sign", "checks"),
    [
        (0.0, "C", False, []),
        # C minus B: -0.025 over all views, and still -0.15 without the view
        (2.75, "B", False, ["ball_mean", "ball_each_seed", "ball_upper_end"]),
        # +0.05 over all views
        (4.4, "B", True, ["ball_mean", "ball_each_seed", "ball_upper_end", "raw_ball"]),
    ],
)
def test_the_side_table_shows_a_difference_and_never_decides(
    monkeypatch, amount, choice, sign, checks
) -> None:
    rows = worse_in_the_left_out_view(view_rows(), amount)
    before = copy.deepcopy(rows)
    result = report(rows, COVER, "confirmed")
    side = result["without_view"]
    assert (side["left_out"], side["views"]) == ("clip_002-cam0", 21)
    assert side["used_for_decision"] is False and "choice" not in side
    assert side["checks"] == dict.fromkeys(side["checks"], True)
    assert len(side["checks"]) == 7
    assert side["differs"] == dict(ball_sign=sign, checks=checks)
    assert result["decision"]["choice"] == choice
    last = lines(result)[-1]
    assert last.startswith("!!! 食い違い !!!") == bool(checks)
    assert ("符号が逆" in last) == sign
    assert all(f"{name} が不合格→合格" in last for name in checks)
    # Everything else is bit for bit what it is without the side table.
    assert rows == before
    monkeypatch.setattr(common, "side_table", lambda *_: None)
    plain = report(rows, COVER, "confirmed")
    assert json.dumps(dict(result, without_view=None)) == json.dumps(plain)


def test_the_side_table_repeats_the_registered_rules_on_the_other_views() -> None:
    rng = np.random.default_rng(1)
    rows = [
        dict(r, metrics={k: v + rng.normal() for k, v in r["metrics"].items()})
        for r in view_rows()
    ]
    side = report(rows, COVER, "confirmed")["without_view"]

    def rally(teacher: str, condition: str, stage: str, clip: str, key: str) -> float:
        """Views, then seeds."""
        seeds = []
        for seed in (42, 43):
            want = (teacher, condition, stage, clip, seed)
            views = [
                r["metrics"][key]
                for r in rows
                if (r["teacher"], r["condition"], r["stage"], r["clip"], r["seed"])
                == want
                and (clip, r["camera"]) != ("clip_002", "cam0")
            ]
            assert len(views) == (1 if clip == "clip_002" else 2)
            seeds.append(sum(views) / len(views))
        return sum(seeds) / 2

    draws = np.random.default_rng(42).integers(0, 11, (10000, 11))
    for teacher in (COMMON_NEW, COMMON_OLD):
        for stage in STAGES:
            found = side["contrasts"][teacher][stage][MAIN]["mean"]
            for key in ("ball_m", "pelvis_m", "mpjpe_mm"):
                b, c = (
                    np.array([rally(teacher, x, stage, clip, key) for clip in CLIPS])
                    for x in ("B", "C")
                )
                assert found[key]["mean"] == pytest.approx((c - b).mean())
                ends = np.percentile((c - b)[draws].mean(1), [2.5, 97.5])
                assert found[key]["ci95"] == pytest.approx(ends)
                table = side["scores"][teacher][stage]
                assert table["C"]["mean"][key] == pytest.approx(c.mean())


def test_the_side_table_needs_the_view_in_every_run_and_a_decision() -> None:
    rows = view_rows()
    view = [r for r in rows if (r["clip"], r["camera"]) == ("clip_002", "cam0")]
    for lost in (view, [r for r in view if (r["condition"], r["seed"]) == ("A", 43)]):
        with pytest.raises(ValueError, match="without the view clip_002-cam0"):
            report([r for r in rows if r not in lost], COVER, "confirmed")
    result = report(rows, COVER, "provisional")
    assert result["without_view"]["differs"] is None
    assert "比べられない ['the teachers are provisional']" in lines(result)[-1]


class Teacher:
    def __init__(self, digest: str):
        self.sha256 = digest


@pytest.mark.parametrize("condition", list(CONDITIONS))
def test_a_run_counts_only_with_its_own_seed_teacher_and_inputs(
    tmp_path, condition
) -> None:
    name, version = CONDITIONS[condition]
    teachers = cast(Any, {COMMON_OLD: Teacher("old"), COMMON_NEW: Teacher("new")})
    digest = {None: TEACHER, COMMON_OLD: "old", COMMON_NEW: "new"}[version]
    teacher = {} if version is None else dict(teacher_version=version)
    summary: dict[str, Any] = dict(
        experiment=f"{name}-43",
        config=dict(seed=43, **teacher),
        dataset=dict(
            teacher,
            teacher_sha256=digest,
            inputs_sha256=INPUT_SHA,
            skeleton_sha256=SKELETON_SHA,
            ball_sha256=BALL_SHA,
            feature_manifest_sha256="features",
        ),
        generation_weights="ema",
        source_run="run",
        source_sha256="checkpoint",
    )

    def read(**changes):
        (tmp_path / "summary.json").write_text(json.dumps({**summary, **changes}))
        return read_run(tmp_path, teachers)

    run = read()
    assert (run.condition, run.seed, run.version) == (condition, 43, version)
    first = replace(run, seed=42)
    distinct([first, run])
    with pytest.raises(ValueError, match="distinct"):
        distinct([run, run])
    features = dict(summary["dataset"], feature_manifest_sha256="another")
    with pytest.raises(ValueError, match="other video features"):
        distinct([first, read(dataset=features)])
    other = COMMON_OLD if version == COMMON_NEW else COMMON_NEW
    for changes in (
        dict(experiment=name),  # its seed is 42
        dict(experiment="e033-other"),
        dict(config=dict(summary["config"], teacher_version=other)),
        dict(dataset=dict(summary["dataset"], teacher_version=other)),
        dict(dataset=dict(summary["dataset"], teacher_sha256="another")),
        dict(dataset=dict(summary["dataset"], ball_sha256="another")),
        dict(generation_weights="online"),
    ):
        with pytest.raises(ValueError):
            read(**changes)


F = 30


def scene_example() -> tuple[Example, Motion, Motion]:
    """The ball goes from the near to the far side at frame 20. No prediction moves."""
    valid: np.ndarray = np.ones((F, 4), bool)
    valid[:15, 3] = False
    pelvis = valid.copy()
    pelvis[:3, 3] = True  # a place without a pose
    truth = Motion(
        np.zeros((F, 3)),
        np.tile([[0.0, -5, 1], [4, -5, 1], [0, 5, 1], [4, 5, 1]], (F, 1, 1)),
        np.tile(np.eye(3), (F, 4, 1, 1)),
        np.zeros((F, 4, 22, 3)),
        np.zeros((F, 4, 17, 3)),
    )
    truth.ball[:, 1] = np.where(np.arange(F) < 20, -1, 1)
    points = torch.ones(F, 4)
    for start, end in ((0, 4), (6, 11), (12, 28)):  # 4, 5 and 16 frames
        points[start:end, 3] = 0
    weight: np.ndarray = np.ones(F, np.float32)
    weight[[0, 29]] = 0
    e = Example(
        dict(clip="clip_000", camera="cam0"),
        dict(frame=np.arange(F) * 2, K=np.eye(3), R=np.eye(3), t=np.array([0, 9.0, 9])),
        dict(
            ball_weight=weight,
            ball_3d=truth.ball.astype(np.float32),
            ball_intervals=np.array([[0, 50]], np.int32),  # the first 26 frames
            cam0_frame=np.arange(F) * 2 + 0.5,
            event_frame=np.array([10.0, 20.0, 44.0]),
            event_kind=np.array(["shot", "net", "shot"]),
            player_smpl_valid=valid,
            player_pelvis_weight=pelvis.astype(np.float32),
            player_kp_3d=np.zeros((F, 4, 17, 3)),
            player_kp_3d_vis=np.ones((F, 4, 17), bool),
            body_camera_matches=np.ones(4, bool),
        ),
        (),
        ball_2d=points,
    )
    guess = Motion(*(x.copy() for x in vars(truth).values()))
    guess.ball[:, 2] = np.arange(F)  # the error of frame k is k metres
    guess.pelvis[:, 3, 2] += np.where(valid[:, 3], 0.4, 2.2)
    return e, truth, guess


def test_strata_follow_the_natural_gaps_events_and_sides() -> None:
    assert gap_lengths(np.array([1, 1, 0, 1, 0, 0, 1], bool)).tolist() == [
        2, 2, 0, 1, 0, 0, 1,
    ]  # fmt: skip
    e, truth, guess = scene_example()
    row = measure(e, truth, guess, groups=True)
    assert row["strata"] == pytest.approx(
        {
            "ball_m/seen": np.mean([4, 5, 11, 28]),
            "ball_m/unseen_1_4": 2,  # 1 to 3
            "ball_m/unseen_5_15": 8,  # 6 to 10
            "ball_m/unseen_16_up": 19.5,  # 12 to 27
            # Within 4 frames of cam0 of 10 and 44: 3 to 6 and 20 to 23
            "ball_m/shot": np.mean([3, 4, 5, 6, 20, 21, 22, 23]),
            "ball_m/bounce": None,
            "ball_m/near": 10,  # 1 to 19
            "ball_m/far": 24,  # 20 to 28
            "pelvis_m/near": 0,
            "pelvis_m/far": 0.4 / 3,
            "mpjpe_mm/near": 0,
            "mpjpe_mm/far": 0,
        }
    )
    assert row["metrics"]["pelvis_m"] == pytest.approx(15 * 0.4 / 105)
    # The three places without a pose count here only.
    located = (15 * 0.4 + 3 * 2.2) / 108
    assert row["metrics"]["pelvis_located_m"] == pytest.approx(located)
    cover = coverage(e)
    # The ball is in play until frame 24, and has no label at frame 0.
    assert cover["ball_m/unseen_1_4"] == (3, 4)
    assert cover["ball_m/bounce"] == (0, 0)
    assert cover["ball_m/far"] == (9, None)
    assert cover["pelvis_m/far"] == (45, 60)
    total = summed([dict(clip=c, groups=cover) for c in ("a", "a", "b")])
    assert total["ball_m/unseen_1_4"] == dict(
        rallies=2, views=3, scored=9, total=12, excluded_fraction=0.25
    )
    assert total["ball_m/bounce"]["rallies"] == 0
    assert total["ball_m/bounce"]["excluded_fraction"] is None


def test_a_run_without_detections_has_the_same_scores_and_fewer_groups() -> None:
    e, truth, guess = scene_example()
    seen, alone = (
        measure(x, truth, guess, groups=True) for x in (e, replace(e, ball_2d=None))
    )
    assert alone["metrics"] == seen["metrics"]
    # The camera looks along +Y, so an error in height has no depth.
    assert alone["metrics"]["ball_height_m"] == pytest.approx(np.arange(1, 29).mean())
    dropped = seen["strata"].keys() - alone["strata"].keys()
    assert dropped == {f"ball_m/{k}" for k in ("seen", *GAPS)}
    assert alone["strata"] == {k: seen["strata"][k] for k in alone["strata"]}
    cover = coverage(replace(e, ball_2d=None))
    assert cover == {k: v for k, v in coverage(e).items() if k not in dropped}


def test_an_empty_slot_is_no_unscored_player() -> None:
    """In singles each side has one player, so all of their times can be scored."""
    e, _, _ = scene_example()
    e.teacher["player_smpl_valid"][:, [0, 2]] = False
    cover = coverage(replace(e, player_slots=(False, True, False, True)))
    assert cover["pelvis_m/near"] == (30, 30)
    assert cover["mpjpe_mm/far"] == (15, 30)
    assert coverage(e)["pelvis_m/near"] == (30, 60)  # an undetected partner


def test_ball_velocity_counts_labelled_pairs_also_across_a_shot() -> None:
    e, truth, guess = scene_example()  # labels from frame 1 to 28, a shot at 22
    e.teacher["ball_weight"][10] = 0
    guess.ball[:] = truth.ball + 5  # a constant error is no velocity
    guess.ball[22:] += [0.6, 0, 0.8]  # one step of 1 m, at the shot
    guess.ball[10] = 99
    row = measure(e, truth, guess, groups=False)["metrics"]
    # 8 pairs before frame 10 and 17 after it
    assert row["ball_velocity_mps"] == pytest.approx(30 / 25)
    single = np.arange(F) == 4
    assert ball_velocity(guess, truth, single) is None


def test_arm_motion_and_the_floor_count_only_frames_with_a_pose() -> None:
    e, truth, guess = scene_example()  # Slot 4 has a pose from frame 15 on.
    elbow, wrist, shoulder, foot = 19, 20, 16, 10
    step = np.arange(F) / 1000
    truth.relative[:, 0, wrist, 0] = 3 * step
    guess.relative[:, 0, wrist, 1] = 4 * step  # 5 mm off in each of 29 steps
    guess.relative[:, 1, elbow] += 1  # a constant error is no motion
    guess.relative[:, 1, shoulder, 0] = 50 * step  # not an arm joint here
    guess.relative[20:, 3, wrist, 0] = 0.1  # one step of 100 mm
    guess.relative[:15, 3, :, 2] = -9  # far below the floor, but without a pose
    # The pelvis is 1 m high.
    truth.relative[:, 0, foot, 2] = -1.02
    guess.relative[:, 0, foot, 2] = -1.05
    guess.relative[:, 1, foot, 2] = -0.9  # above the floor
    swapped = guess.ordered([1, 0, 2, 3])
    for prediction in (guess, swapped):
        row = measure(e, truth, prediction, groups=False)["metrics"]
        # 3 * 29 + 14 pairs of frames with 4 joints, 3 * 30 + 15 poses with 22 joints
        assert row["arm_motion_mm"] == pytest.approx((29 * 5 + 100) / (101 * 4))
        assert row["below_floor_mm"] == pytest.approx(30 * 50 / (105 * 22))
        assert row["below_floor_teacher_mm"] == pytest.approx(30 * 20 / (105 * 22))
    single: np.ndarray = np.zeros((F, 4), bool)
    assert below_floor(guess, single) is None
    single[4, 0] = True
    assert arm_motion(guess, truth, single) is None
    assert below_floor(guess, single) == pytest.approx(50 / 22)


def test_every_run_is_corrected_with_its_own_camera_before_any_teacher_is_read(
    tmp_path,
) -> None:
    example, _, _ = scene_example()
    row = dict(example.row, split="val", file="clip_000-cam0.npz", frames=F)
    raw = Scene(torch.zeros(F, 3), torch.zeros(F, 4, 135), torch.ones(4, 11))
    events: list[str] = []

    class Labels:
        def __init__(self, version: str, height: float):
            self.version, self.height, self.sha256 = version, height, version

        def camera(self, row, table):
            return dict(table, t=np.array([0, 9.0, self.height]))

        def read(self, row, table):
            events.append(f"teacher {self.version}")
            ball: np.ndarray = np.full((F, 3), self.height, np.float32)
            weight = example.teacher["player_smpl_valid"].astype(np.float32)
            arrays = Scene(torch.from_numpy(ball), *raw[1:]).arrays()
            return dict(example.teacher, player_weight=weight, **arrays)

    class Post:
        def body(self, scene):
            joints = np.zeros((F, 4, 22, 3))
            turn = np.tile(np.eye(3), (F, 4, 1, 1))
            pelvis = scene.players[..., :3].numpy()
            return Motion(scene.ball.numpy(), pelvis, turn, joints, joints[:, :, :17])

        def __call__(self, scene, camera, pose, detector):
            events.append(f"post2 {camera.translation[2]:g}")
            return scene, self.body(scene)

    class Table:
        def read(self, row, table=None):
            return example.table if table is None else example.ball_2d

    labels = {COMMON_NEW: Labels(COMMON_NEW, 2), COMMON_OLD: Labels(COMMON_OLD, 1)}
    teachers, post = cast(Any, labels), cast(Any, Post())
    runs = []
    for condition, (name, version) in list(CONDITIONS.items())[:3]:
        for directory in (tmp_path / "in" / name, tmp_path / "out" / name):
            directory.mkdir(parents=True)
        np.savez(tmp_path / "in" / name / row["file"], **raw.arrays())
        source = dict(experiment=name)
        runs.append(Run(condition, 42, tmp_path / "in" / name, version, source))
    stores = Stores(*[Table()] * 4)
    rows, cover = score_view(row, runs, stores, post, teachers, None, tmp_path / "out")
    assert events == [
        "post2 9",  # A: the camera of the input
        "post2 1",
        "post2 2",
        f"teacher {COMMON_NEW}",
        f"teacher {COMMON_OLD}",
    ]
    assert len(list((tmp_path / "out").glob("*/*.npz"))) == 3
    # Each teacher scores all runs: 2 and 1 metres off in every coordinate.
    assert {(r["teacher"], r["condition"]): r["metrics"]["ball_m"] for r in rows} == (
        pytest.approx(
            {
                (name, condition): height * 3**0.5
                for name, height in ((COMMON_NEW, 2), (COMMON_OLD, 1))
                for condition in ("A", "A-pair", "B")
            }
        )
    )
    assert set(cover) == set(teachers)
    with pytest.raises(ValueError, match="Only the validation"):
        score_view(
            dict(row, split="test"), runs, stores, post, teachers, None, tmp_path
        )
