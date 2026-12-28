"""The tables of the run on all matches, on numbers small enough to check by hand."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.tasks.mono_scene_fm.allmatch import tables
from src.tasks.mono_scene_fm.allmatch.data import MODEL_INPUTS
from src.tasks.mono_scene_fm.allmatch.tables import (
    ADDED,
    E034,
    FIRST,
    HELD_OUT,
    lines,
    notes_beside,
    read_run,
    report,
    score_view,
    worst_times,
)
from src.tasks.mono_scene_fm.configuration.experiments import experiments
from src.tasks.mono_scene_fm.evaluation.body import Motion
from src.tasks.mono_scene_fm.evaluation.common import MEASURES
from src.tasks.mono_scene_fm.evaluation.metrics import PRIMARY

# The ball error of the run. The other cells follow from it.
VIEWS = {
    ("match_001-clip_009", "cam0"): 1.0,
    ("match_001-clip_012", "cam3"): 2.0,
    ("video_002-clip_000", "cam0"): 1.0,
    ("video_002-clip_000", "cam1"): 3.0,
    ("video_002-clip_005", "cam1"): 4.0,
    ("match_006-clip_024", "cam0"): 6.0,
}
E005, E029 = "e005-vjepa-fm", "e029-vjepa-comb"
OTHERS = {E005, E029, f"{E029} after post2"}
IDENTITY = [0, 1, 2, 3]


def view(clip: str, camera: str) -> dict[str, Any]:
    match = "match_001" if clip.startswith("match_001") else HELD_OUT
    return dict(clip=clip, camera=camera, file=f"{clip}-{camera}.npz", match=match)


def scored_rows() -> list[dict[str, Any]]:
    """The earlier runs stand beside this one on match_001 alone. Post2 halves E029."""
    rows = []
    for (clip, camera), base in VIEWS.items():
        found = {(E034, "raw"): base}
        if clip.startswith("match_001"):
            found |= {
                (E005, "raw"): base + 1,
                (E029, "raw"): base + 3,
                (E029, "post2"): (base + 3) / 2,
            }
        for (name, stage), error in found.items():
            metrics = dict.fromkeys(MEASURES, 0.0) | dict(ball_m=error)
            rows.append(
                dict(
                    clip=clip,
                    camera=camera,
                    teacher_sha256="t",
                    condition=name,
                    seed=42,
                    stage=stage,
                    order=IDENTITY,
                    metrics=metrics,
                    # Nobody labelled the ball near a bounce of one clip.
                    strata={
                        "ball_m/bounce": None if clip == "video_002-clip_005" else error
                    },
                    worst=dict.fromkeys(
                        PRIMARY, [dict(error=2 * error, time=3, frame=6)]
                    ),
                )
            )
    return rows


def of(rows: list[dict[str, Any]]) -> dict[str, Any]:
    views = {f"{c}-{v}.npz": view(c, v) for c, v in VIEWS}
    cover = {
        file: dict(clip=row["clip"], groups={"ball_m/bounce": (1, 4)})
        for file, row in views.items()
    }
    pairs: dict[str, Any] = dict(near={}, far={})
    records = {
        file: dict(sides=pairs if row["match"] == "match_001" else {})
        for file, row in views.items()
    }
    notes = notes_beside({r["condition"] for r in rows} - {E034})
    result: dict[str, Any] = report(rows, cover, views, records, E034, notes)
    return result


def test_each_set_has_its_own_mean_and_interval_over_its_own_clips() -> None:
    result = of(scored_rows())
    assert {k: v["views"] for k, v in result["sets"].items()} == {
        "match_001": 2,
        HELD_OUT: 4,
        FIRST: 3,
        ADDED: 1,
    }

    def cell(part: str, key: str = "scores", metric: str = "ball_m") -> Any:
        return result["sets"][part][key][E034][metric]

    # Cameras before clips: (1 + 3) / 2, 4 and 6, and not the mean of four views.
    # One draw in 27 holds the same clip three times, more than the 2.5% at each end.
    assert cell(HELD_OUT) == dict(rallies=3, mean=4.0, ci95=[2.0, 6.0])
    assert cell(FIRST) == dict(rallies=2, mean=3.0, ci95=[2.0, 4.0])
    # One clip has no interval.
    assert cell(ADDED) == dict(rallies=1, mean=6.0, ci95=None)
    # Every other measure has one too.
    assert result["sets"][HELD_OUT]["scores"][E034].keys() == set(MEASURES)
    # A clip without the group counts nowhere, and the table says how many are left.
    bounce = cell(HELD_OUT, "strata", "ball_m/bounce")
    assert bounce == dict(rallies=2, mean=4.0, ci95=[2.0, 6.0])
    cover = result["sets"][HELD_OUT]["coverage"]["ball_m/bounce"]
    assert (cover["scored"], cover["total"]) == (4, 16)

    text = "\n".join(lines(result))
    assert "同じ日・同じ設置" in text and "2D検出もカメラも読まず" in text
    assert f"{E034}: 4.000 [2.000, 6.000]" in text


def test_reordered_sides_are_counted_for_doubles_apart_for_near_and_far() -> None:
    rows = scored_rows()
    own = [r for r in rows if r["condition"] == E034 and "match_001" in r["clip"]]
    own[0].update(order=[1, 0, 3, 2])
    own[0]["metrics"]["id_switches"] = 4.0  # twice at one side, for both partners
    own[1].update(order=[0, 1, 3, 2])
    result = of(rows)
    found = result["sets"]["match_001"]["names"]
    assert found[E034] == dict(
        views=2,
        doubles=2,
        sides=4,
        sides_reordered=3,
        reordered=dict(near=1, far=2),
        views_with_changes_inside=1,
        changes_inside=4.0,
    )
    assert found.keys() == {E034} | OTHERS
    assert all(found[name]["sides_reordered"] == 0 for name in OTHERS)
    singles = result["sets"][HELD_OUT]["names"][E034]
    assert (singles["views"], singles["sides"], singles["sides_reordered"]) == (4, 0, 0)
    text = "\n".join(lines(result))
    assert f"sides reordered, {E034}: 3 of 4 (near 1, far 2)" in text
    # Singles have nobody to take the other name.
    rows[-1].update(order=[1, 0, 2, 3])
    with pytest.raises(ValueError, match="singles have no partners"):
        of(rows)


def test_the_interval_draws_as_the_scores_of_e033_do() -> None:
    """Ten thousand draws of clips with seed 42, in the order of their names."""
    values = np.random.default_rng(0).normal(1, 0.3, 11)
    clips = {f"clip_{i:03}": dict(ball_m=float(v)) for i, v in enumerate(values)}
    backwards = dict(reversed(clips.items()))
    found = tables.over_clips(backwards)["ball_m"]
    index = np.random.default_rng(42).integers(0, 11, size=(10000, 11))
    bounds = [float(np.quantile(values[index].mean(1), q)) for q in (0.025, 0.975)]
    assert found["ci95"] == pytest.approx(bounds, abs=1e-12)
    assert found["mean"] == pytest.approx(values.mean())


def test_the_earlier_runs_stand_beside_the_run_on_match_001_alone() -> None:
    rows = scored_rows()
    result = of(rows)
    for name, part in result["sets"].items():
        expected = {E034} | (OTHERS if name == "match_001" else set())
        assert part["scores"].keys() == expected
        assert len(part["differences"]["scores"]) == len(expected) - 1
    found = result["sets"]["match_001"]["differences"]["scores"]
    # 1.5 of the run against 2.5, 4.5 and 2.25.
    for name, gain in ((E005, -1.0), (E029, -3.0), (f"{E029} after post2", -0.75)):
        assert found[f"{E034} minus {name}"]["ball_m"]["mean"] == gain
    note = result["notes"]["reference"]
    assert "旧校正" in note
    configs = experiments()
    for name, views in ((E034, 640), (E005, 176), (E029, 176)):
        assert f"約{configs[name].updates / views:.0f}回" in note
    alone = of([r for r in rows if r["condition"] == E034])
    assert "reference" not in alone["notes"]
    for name, part in alone["sets"].items():
        assert part["scores"][E034] == result["sets"][name]["scores"][E034]
        assert part["differences"]["scores"] == {}


def test_failures_are_the_three_worst_views_of_the_run() -> None:
    rows = scored_rows()
    for row in rows:
        if row["condition"] != E034:
            row["metrics"]["ball_m"] = 100.0  # no failure of another run is listed
        if row["clip"] == "match_006-clip_024":
            row["metrics"]["mpjpe_mm"] = None  # nobody was labelled
    result = of(rows)
    found = {name: part.get("failures") for name, part in result["sets"].items()}
    assert found[FIRST] is None and found[ADDED] is None  # parts of match_006
    listed = [(v["clip"], v["camera"], v["error"]) for v in found[HELD_OUT]["ball_m"]]
    assert listed == [
        ("match_006-clip_024", "cam0", 6.0),
        ("video_002-clip_005", "cam1", 4.0),
        ("video_002-clip_000", "cam1", 3.0),
    ]
    assert found[HELD_OUT]["ball_m"][0]["times"] == [dict(error=12.0, time=3, frame=6)]
    clips = {v["clip"] for v in found[HELD_OUT]["mpjpe_mm"]}
    assert clips == {"video_002-clip_000", "video_002-clip_005"}
    assert [v["error"] for v in found["match_001"]["ball_m"]] == [2.0, 1.0]
    text = "\n".join(lines(result))
    assert "match_006-clip_024-cam0 6.000 (12.000 at frame 6)" in text


def test_the_worst_times_are_labelled_and_half_a_second_apart() -> None:
    n = 100
    truth = Motion(
        np.zeros((n, 3)),
        np.zeros((n, 4, 3)),
        np.zeros((n, 4, 3, 3)),
        np.zeros((n, 4, 22, 3)),
        np.zeros((n, 4, 17, 3)),
    )
    ball, pelvis = np.zeros((n, 3)), np.zeros((n, 4, 3))
    ball[:, 0] = 0.01 * np.arange(n)[::-1]  # 0.99 at first, zero at last
    ball[40, 0], ball[41:55, 0], ball[60, 0] = 9, 8, 50
    pelvis[20, 0, 1], pelvis[21, 3, 2], pelvis[22, 3, 2] = 3, 5, 4
    pelvis[70, 1] = 100
    weight = np.ones(n)
    posed: np.ndarray = np.ones((n, 4), bool)
    weight[60] = 0  # found by no two cameras: not an error of the model
    posed[70, 1] = False
    e: Any = SimpleNamespace(
        table=dict(frame=2 * np.arange(n)),
        ball_2d=None,
        teacher=dict(
            ball_weight=weight,
            player_smpl_valid=posed,
            cam0_frame=2.0 * np.arange(n),
            event_frame=np.array([82.0]),
            event_kind=np.array(["shot"]),
        ),
    )
    guess = Motion(ball, pelvis, truth.rotation, truth.relative, truth.coco)
    found = worst_times(e, truth, guess)
    # The whole of 41 to 54 belongs to the time of 40. Then the start, and 15 later.
    assert [(t["time"], t["frame"]) for t in found["ball_m"]] == [
        (40, 80),
        (0, 0),
        (15, 30),
    ]
    assert found["ball_m"][0]["error"] == 9.0
    assert found["ball_m"][0]["groups"] == ["shot"]
    assert found["ball_m"][1]["groups"] == []
    # Two players may be wrong at once.
    assert [(t["time"], t["player"], t["error"]) for t in found["pelvis_m"][:2]] == [
        (21, 3, 5.0),
        (20, 0, 3.0),
    ]
    weight[:] = 0
    assert worst_times(e, truth, guess)["ball_m"] == []


@pytest.fixture
def finished(tmp_path: Path) -> tuple[Path, Any, dict[str, Any]]:
    directory = tmp_path / E034
    rows = {
        "match_001": [view("match_001-clip_009", "cam0")],
        HELD_OUT: [view("video_002-clip_000", "cam1")],
    }
    for part, own in rows.items():
        (directory / part / "predictions").mkdir(parents=True)
        for row in own:
            (directory / part / "predictions" / row["file"]).touch()
    data = SimpleNamespace(
        source=SimpleNamespace(manifest_sha="i"),
        teacher=SimpleNamespace(sha256="t"),
        scored_rows=lambda: rows,
    )
    config = json.loads(experiments()[E034].model_dump_json())
    config["features"][0].update(revision="r1", dim=1664)  # from the manifest
    summary = dict(
        experiment=E034,
        config=config,
        generation_weights="ema",
        dataset=dict(
            inputs_sha256="i",
            model_inputs=MODEL_INPUTS,
            teacher_sha256="t",
            features={"v": "1"},
        ),
        source_run="run",
        source_sha256="c",
        training_commit="x",
    )
    return directory, data, summary


def write(directory: Path, summary: dict[str, Any]) -> None:
    (directory / "summary.json").write_text(json.dumps(summary))


def test_the_run_is_read_with_its_length(finished: Any) -> None:
    directory, data, summary = finished
    write(directory, summary)
    run = read_run(directory, data)
    assert (run.name, run.seed) == (E034, 42)
    assert run.source["examples_seen"] == 50000 / 640  # about 78 for each view
    assert run.prediction(view("video_002-clip_000", "cam1")).exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda s: s.update(experiment="e033-b"), "Expected e034-allmatch-video"),
        (lambda s: s["config"].update(updates=20000), "other settings"),
        (lambda s: s["config"].update(seed=43), "other settings"),
        (lambda s: s["config"]["features"][0].update(version="v9"), "other settings"),
        (lambda s: s["dataset"].update(teacher_sha256="old"), "other versions"),
        (lambda s: s["config"].update(ball_2d=True), "other settings"),
        (lambda s: s["dataset"].pop("model_inputs"), "other versions"),
        (lambda s: s.update(generation_weights="model"), "other versions or weights"),
    ],
)
def test_other_runs_are_refused(change: Any, message: str, finished: Any) -> None:
    directory, data, summary = finished
    change(summary)
    write(directory, summary)
    with pytest.raises(ValueError, match=message):
        read_run(directory, data)


def test_every_view_has_to_be_there(finished: Any) -> None:
    directory, data, summary = finished
    write(directory, summary)
    (directory / "match_001/predictions/match_002-clip_000-cam0.npz").touch()
    with pytest.raises(ValueError, match="match_001/predictions: expected its 1 views"):
        read_run(directory, data)


def test_no_view_that_trains_is_scored() -> None:
    row = view("video_000-clip_000", "cam0") | dict(split="train")
    unused: Any = None
    with pytest.raises(ValueError, match="train nothing"):
        score_view(row, [], unused, unused, unused)
    assert tables.sets_of(view("match_006-clip_037", "cam2")) == (HELD_OUT, ADDED)
