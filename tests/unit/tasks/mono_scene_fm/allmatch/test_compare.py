"""The comparison of E034 with E033, on numbers small enough to check by hand."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.tasks.mono_scene_fm.allmatch import compare
from src.tasks.mono_scene_fm.allmatch.compare import (
    ADDED,
    CONDITIONS,
    CONTRASTS,
    FIRST,
    HELD_OUT,
    distinct,
    lines,
    read_run,
    report,
    score_view,
)
from src.tasks.mono_scene_fm.configuration.experiments import experiments
from src.tasks.mono_scene_fm.evaluation.common import MEASURES

# The ball error of e033-b, seed 42, raw. The other cells add to it.
VIEWS = {
    ("match_001-clip_009", "cam0"): 1.0,
    ("match_001-clip_012", "cam3"): 2.0,
    ("video_002-clip_000", "cam0"): 1.0,
    ("video_002-clip_000", "cam1"): 3.0,
    ("video_002-clip_005", "cam1"): 4.0,
    ("match_006-clip_024", "cam0"): 6.0,
}
IDENTITY = [0, 1, 2, 3]


def view(clip: str, camera: str) -> dict[str, Any]:
    match = "match_001" if clip.startswith("match_001") else HELD_OUT
    return dict(clip=clip, camera=camera, file=f"{clip}-{camera}.npz", match=match)


def scored_rows(gain: dict[str, float]) -> list[dict[str, Any]]:
    """More matches take ``gain`` off a set, twice as much of it for seed 43."""
    rows = []
    for (clip, camera), base in VIEWS.items():
        for condition in ("e033-b", "e034-allmatch-b"):
            for seed in (42, 43):
                for stage in ("raw", "post2"):
                    ball = base + (0.5 if seed == 43 else 0)
                    if condition == "e034-allmatch-b":
                        ball -= gain[clip.split("-")[0]] * (2 if seed == 43 else 1)
                    if stage == "post2":
                        ball /= 2
                    metrics = dict.fromkeys(MEASURES, 0.0) | dict(ball_m=ball)
                    # Nobody labelled the ball near a bounce of one clip.
                    bounce = None if clip == "video_002-clip_005" else ball
                    rows.append(
                        dict(
                            clip=clip,
                            camera=camera,
                            teacher_sha256="t",
                            condition=condition,
                            seed=seed,
                            stage=stage,
                            order=IDENTITY,
                            metrics=metrics,
                            strata={"ball_m/bounce": bounce},
                        )
                    )
    return rows


def tables(rows: list[dict[str, Any]]) -> dict[str, Any]:
    views = {f"{c}-{v}.npz": view(c, v) for c, v in VIEWS}
    cover = {
        file: dict(clip=row["clip"], groups={"ball_m/bounce": (1, 4)})
        for file, row in views.items()
    }
    side = dict(decided=True)
    records = {f: dict(order=IDENTITY, sides=dict(near=side)) for f in views}
    result: dict[str, Any] = report(rows, cover, views, records)
    return result


def test_each_set_has_its_own_difference_over_its_own_rallies() -> None:
    gain = dict(match_001=0.0, video_002=0.2, match_006=0.4)
    result = tables(scored_rows(gain))
    assert result["sets"].keys() == {"match_001", HELD_OUT, FIRST, ADDED}
    assert {k: v["views"] for k, v in result["sets"].items()} == {
        "match_001": 2,
        HELD_OUT: 4,
        FIRST: 3,
        ADDED: 1,
    }
    name = "e034-allmatch-b minus e033-b"

    def found(part: str, stage: str, field: str = "metrics") -> Any:
        return result["sets"][part]["contrasts"][stage][field][name]

    # Seed 42 gains g and seed 43 gains 2 g. Post2 halves every error here.
    for part, raw in ((FIRST, -0.3), (ADDED, -0.6), ("match_001", 0.0)):
        assert found(part, "raw")["mean"]["ball_m"]["mean"] == pytest.approx(raw)
        assert found(part, "post2")["mean"]["ball_m"]["mean"] == pytest.approx(raw / 2)
    # Three rallies, and not four views: two of 0.3 and one of 0.6.
    both = found(HELD_OUT, "raw")
    assert both["mean"]["ball_m"]["rallies"] == 3
    assert both["mean"]["ball_m"]["mean"] == pytest.approx(-0.4)
    low, high = both["mean"]["ball_m"]["ci95"]
    assert low == pytest.approx(-0.6) and high == pytest.approx(-0.3)
    assert both["by_seed"][42]["ball_m"]["mean"] == pytest.approx(-0.8 / 3)
    assert both["by_seed"][43]["ball_m"]["mean"] == pytest.approx(-1.6 / 3)
    # One rally has no interval.
    assert found(ADDED, "raw")["mean"]["ball_m"]["ci95"] is None
    # Cameras before rallies: ((1 + 3) / 2 + 4 + 6) / 3, and half a metre for seed 43.
    scores = result["sets"][HELD_OUT]["scores"]["raw"]["e033-b"]
    assert scores["42"]["ball_m"] == pytest.approx(4.0)
    assert scores["mean"]["ball_m"] == pytest.approx(4.25)
    # A rally without the group counts nowhere, and the table says how many are left.
    strata = result["sets"][HELD_OUT]["strata"]["raw"]["e033-b"]["42"]
    assert strata["ball_m/bounce"] == pytest.approx(4.0)  # 2 and 6
    assert strata["ball_m/bounce_rallies"] == 2
    bounce = found(HELD_OUT, "raw", "strata")["mean"]["ball_m/bounce"]
    assert bounce["rallies"] == 2 and bounce["mean"] == pytest.approx(-0.45)
    cover = result["sets"][HELD_OUT]["coverage"]["ball_m/bounce"]
    assert (cover["scored"], cover["total"]) == (4, 16)
    names = result["sets"][HELD_OUT]["names"]["e033-b 42 raw"]
    assert names["views"] == 4 and names["predictions_reordered"] == 0

    text = "\n".join(lines(result))
    assert "同じ日・同じ設置" in text and "球の検出器" in text
    assert "e034-allmatch-c minus e033-ms: missing" in text


def test_a_missing_seed_gives_no_difference() -> None:
    rows = scored_rows(dict(match_001=0.1, video_002=0.1, match_006=0.1))
    left = [r for r in rows if (r["condition"], r["seed"]) != ("e033-b", 43)]
    found = tables(left)["sets"][HELD_OUT]["contrasts"]["post2"]["metrics"]
    assert found["e034-allmatch-b minus e033-b"] == dict(missing=["e033-b seed 43"])
    # A view that one run lacks is not compared either.
    short = [r for r in rows if r["clip"] != "match_006-clip_024" or r["seed"] == 42]
    with pytest.raises(ValueError, match="other clips"):
        tables(short)


def test_each_recipe_is_compared_with_itself() -> None:
    for name, ((more,), (one,)) in CONTRASTS.items():
        assert name == f"{more} minus {one}"
        assert {more, one} <= set(CONDITIONS)
    configs = experiments()
    pairs = {("e034-allmatch-b", "e033-b"), ("e034-allmatch-c", "e033-ms")}
    assert pairs <= {(a, b) for (a,), (b,) in CONTRASTS.values()}
    for more, one in pairs:
        for key in ("tau", "detection_dropout", "seed"):
            assert getattr(configs[more], key) == getattr(configs[one], key)


@pytest.fixture
def finished(tmp_path: Path) -> tuple[Path, Any, dict[str, Any]]:
    name = "e033-ms-43"
    directory = tmp_path / name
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
        skeletons=SimpleNamespace(sha256="s"),
        balls=SimpleNamespace(sha256="b"),
        teacher=SimpleNamespace(sha256="t"),
        scored_rows=lambda: rows,
    )
    config = json.loads(experiments()[name].model_dump_json())
    config["features"][0].update(revision="r1", dim=1664)  # from the manifest
    summary = dict(
        experiment=name,
        config=config,
        generation_weights="ema",
        scored_on=dict(
            inputs_sha256="i",
            skeleton_sha256="s",
            ball_sha256="b",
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


def test_a_run_is_read_with_its_recipe_seed_and_length(finished: Any) -> None:
    directory, data, summary = finished
    write(directory, summary)
    run = read_run(directory, data)
    assert (run.condition, run.seed) == ("e033-ms", 43)
    assert run.source["examples_seen"] == 30000 / 176  # about 170 for each view
    row = view("video_002-clip_000", "cam1")
    assert run.prediction(row).exists()
    other = SimpleNamespace(name="other", source=dict(features={"v": "2"}))
    with pytest.raises(ValueError, match="distinct"):
        distinct([run, run])
    with pytest.raises(ValueError, match="other video features"):
        distinct([run, other])  # type: ignore[list-item]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda s: s.update(experiment="e029-vjepa-comb"), "Not a run"),
        (lambda s: s["config"].update(updates=20000), "other settings"),
        (lambda s: s["config"].update(seed=42), "other settings"),
        (lambda s: s["config"]["features"][0].update(version="v9"), "other settings"),
        (lambda s: s["scored_on"].update(teacher_sha256="old"), "other versions"),
        (lambda s: s["scored_on"].update(skeleton_sha256="old"), "other versions"),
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
    with pytest.raises(ValueError, match="expected the 1 views of match_001"):
        read_run(directory, data)


def test_no_view_that_trains_is_scored() -> None:
    row = view("video_000-clip_000", "cam0") | dict(split="train")
    unused: Any = None
    with pytest.raises(ValueError, match="train nothing"):
        score_view(row, [], unused, unused, unused, unused, Path())
    assert compare.sets_of(view("match_006-clip_037", "cam2")) == (HELD_OUT, ADDED)
