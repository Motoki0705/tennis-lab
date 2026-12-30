"""The weights on the way of one training, from their checkpoints to the tables."""

import json
import shutil
import sys
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.evaluation.compare import interval95
from src.tasks.mono_scene_fm.selfcorrect import (
    curve_details,
    curve_tables,
    curves,
    job,
)
from src.tasks.mono_scene_fm.selfcorrect.config import NAME
from src.tasks.mono_scene_fm.selfcorrect.curve_tables import (
    LAST,
    MEAN,
    PRIMARY,
    REFERENCE,
    TAUGHT,
    VAL,
    decide,
    interval,
    key_of,
    summarize,
)
from src.tasks.mono_scene_fm.selfcorrect.scope import scope_of
from src.tasks.mono_scene_fm.training.saving import LAST as LAST_FILE
from src.tasks.mono_scene_fm.training.saving import LOG, RECOVERY
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import load_json, save_json
from tests.integration.tasks.mono_scene_fm.selfcorrect.test_job import (
    RUN,
    host,
    world,
)
from tests.support.tasks.mono_scene_fm.selfcorrect import stick_figure

__all__ = ["host", "world"]  # the fixtures
VIEW_KEYS = {"set", "view", "match", "clip", "camera", "frames", "updates", "seconds"}


def light(path, whole):
    """What stays of a checkpoint whose optimizer nobody needs."""
    saved = torch.load(whole, weights_only=True)
    keys = [
        "config",
        "commit",
        "dataset",
        "torch",
        "device",
        "step",
        "mean",
        "std",
        "model",
    ]
    averages = {"0.999": saved["averages"]["0.999"]}
    more = dict(averages=averages, taken_from=file_sha256(whole))
    torch.save({k: saved[k] for k in keys} | more, path)
    return more["taken_from"]


@pytest.fixture
def trained(host, tmp_path, monkeypatch):
    """A training of 30 updates, the weights of every tenth and the plan for them."""
    output = host.start(RUN, "train", NAME)
    kept = host.world.root / "kept-checkpoints" / RUN
    kept.mkdir(parents=True)
    # The two of the recovery take turns, and the last one stays by itself.
    where = {torch.load(output / f, weights_only=True)["step"]: f for f in RECOVERY}
    taken = light(kept / "step-10.ckpt", output / where[10])
    shutil.copy(output / where[20], kept / "step-20.ckpt")
    files = {10: kept / "step-10.ckpt", 20: kept / "step-20.ckpt"}
    files[30] = output / LAST_FILE

    def write(**changes):
        weights = [
            dict(
                updates=n, sha256=file_sha256(f), taken_from=taken if n == 10 else None
            )
            for n, f in files.items()
        ]
        plan = dict(
            training=RUN,
            commit="abc",
            log_sha256=file_sha256(output / LOG),
            weights=weights,
        )
        save_json(plan | changes, tmp_path / "plan.json")
        return weights

    write()
    monkeypatch.setattr(curves, "PLAN", tmp_path / "plan.json")
    taught = dict(taught_001=dict(match_001=2), taught_others=dict(match_002=4))
    monkeypatch.setattr(curves, "TAUGHT", taught)
    monkeypatch.setattr(curve_tables, "REFERENCE", "20")
    monkeypatch.setattr(curve_tables, "LAST", "30")
    host.kept, host.files, host.write = kept, files, write
    return host


def test_the_weights_on_the_way_go_to_the_tables(trained, tmp_path, monkeypatch):
    drawn = len(trained.encoder.scenes)
    output = trained.start("20261230T000000Z-00ab", "curves", NAME, RUN)
    assert len(trained.encoder.scenes) == drawn and not trained.frames_only.scenes
    names = {f.name for f in output.iterdir()}
    assert names == {"about.json", "check.json", "views.jsonl", "summary.json"}
    assert not list(output.parent.glob("tmp*"))
    # The losses are those that the training itself has written down.
    check = load_json(output / "check.json")
    assert check["passed"] and check["share_of_the_limit"] < 0.01
    assert [*check["updates"]] == ["10", "20", "30"]
    totals = {row["logged"]["total"] for row in check["updates"].values()}
    assert len(totals) == 3
    rows = [json.loads(x) for x in (output / "views.jsonl").read_text().splitlines()]
    assert all(row.keys() == VIEW_KEYS for row in rows)
    summary = load_json(output / "summary.json")
    assert [r["view"] for r in rows] == summary["order"]
    assert {k: len(v) for k, v in summary["views"].items()} == dict(
        match_001=1, match_006=4, taught_001=2, taught_others=4
    )
    assert summary["training_commit"] == "abc"
    # The generation is that of the evaluation that has the same sampler alone. The body
    # of its scores has to be the one that the network knows, as on the server.
    monkeypatch.setattr(job, "Body", Mock(load=lambda *_: (stick_figure, "sha")))
    main = trained.start("20261230T000001Z-00ab", "evaluate", NAME, RUN, "main")
    geometry = trained.start(
        "20261230T000002Z-00ab",
        *("evaluate", NAME, RUN, "geometry", "--beside", main.parent.name),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["x", str(output), str(tmp_path / "tables"), "--geometry", str(geometry)],
    )
    curve_tables.main()
    result = load_json(tmp_path / "tables/curves.json")
    assert result["generation"]["compared"] == 10 and result["generation"]["same"]
    assert [*result["sets"]] == ["match_001", "match_006", *TAUGHT]
    found = result["sets"]["taught_others"]
    key = "raw/first/loss/total@0.25"
    own = [
        r["updates"]["30"]["raw"]["first"]["loss"]["total"][1]
        - r["updates"]["20"]["raw"]["first"]["loss"]["total"][1]
        for r in rows
        if r["set"] == "taught_others"
    ]
    change = found["differences"]["30"][key]
    assert change["rallies"] == 4 and change["mean"] == pytest.approx(np.mean(own))
    assert result["verdict"].keys() == {"a", "e", "late_times"}
    text = (tmp_path / "tables/curves.md").read_text()
    assert "(a) 学習データを覚えた" in text and "途中まで" not in text
    assert "「Geometry だけ」の評価: 同じ。" in text
    assert "記録の値の 0.5%（`second/ball` は 3%、" in text
    worst = result["log"]
    row = check["updates"][worst["worst_in"]]
    assert row["share_of_the_limit"] == check["share_of_the_limit"]
    assert row["worst"] == worst["worst"]
    the_details_are_of_the_same_numbers(output, tmp_path / "details", rows, result)

    # A job that ended in the middle of a view.
    short = tmp_path / "short"
    shutil.copytree(output, short)
    whole = (output / "views.jsonl").read_text().splitlines(keepends=True)
    (short / "views.jsonl").write_text("".join(whole[:6]) + whole[6][:100])
    with pytest.raises(ValueError, match="has no end"):
        summarize(short, None, partial=False)
    (short / "views.jsonl").write_text("".join(whole[:6]))
    with pytest.raises(ValueError, match="Only 6 of 11 views"):
        summarize(short, None, partial=False)
    with pytest.raises(ValueError, match="Only 6 of 11 views"):
        curve_details.summarize(short)
    (short / "views.jsonl").write_text("".join(whole[:6]) + whole[6][:100])
    part = summarize(short, None, partial=True)
    assert part["verdict"] is None and part["planned_views"] == 11
    assert sum(x["views"] for x in part["sets"].values()) == 6
    assert "途中まで: 11 視点のうち 6" in curve_tables.markdown(part)
    (short / "views.jsonl").write_text("".join(whole[1:]))
    with pytest.raises(ValueError, match="other views than"):
        summarize(short, None, partial=True)
    # Another generation is no confirmation.
    views = geometry / "steps-16-geometry-only-every-4/match_006/views.json"
    others = load_json(views)
    errors = others[0]["steps"][0]["metrics"]
    before = errors["ball_m"]
    errors["ball_m"] = before + 0.04  # other rounding may do that
    save_json(others, views)
    near = summarize(output, geometry, partial=False)
    assert not near["generation"]["same"]
    assert near["generation"]["largest"]["ball_m"] == pytest.approx(0.04, abs=1e-5)
    name = f"{others[0]['clip']}-{others[0]['camera']}、1 ステップ目の推定"
    assert near["generation"]["largest_in"]["ball_m"] == name
    text = curve_tables.markdown(near)
    assert "**同じではない。**" in text and name in text
    assert "**していない**" in curve_tables.markdown(near | dict(generation=None))
    errors["ball_m"] = before + 0.06
    save_json(others, views)
    with pytest.raises(ValueError, match="not those of the evaluation"):
        summarize(output, geometry, partial=False)


def the_details_are_of_the_same_numbers(output, directory, rows, tables):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "argv", ["x", str(output), str(directory)])
        curve_details.main()
    found = load_json(directory / "details.json")
    for part, change in found["changes"].items():
        assert change == tables["sets"][part]["differences"]["30"]
    assert [*found["neighbours"]["match_006"]] == ["20-30"]
    assert found["neighbours"]["match_006"]["20-30"] == found["changes"]["match_006"]
    # The parts with these weights are the whole loss.
    parts = [k for _, k, _ in curve_tables.PARTS if k != "total"]
    for row in rows:
        loss = row["updates"]["30"]["raw"]["second"]["loss"]
        for i, total in enumerate(loss["total"]):
            own = [found["weights"].get(k, 1) * loss[k][i] for k in parts]
            assert sum(own) == pytest.approx(total, rel=1e-4)
    key = "generation/end/mpjpe_mm"
    left, right = (
        tables["sets"][part]["scores"]["30"][key]
        for part in ("match_006", "taught_others")
    )
    gap = found["gaps"]["match_006 - taught_others"]["30"][key]
    assert gap["mean"] == pytest.approx(left - right)
    assert gap["ci95"][0] <= gap["mean"] <= gap["ci95"][1]
    assert found["gaps"]["match_001 - taught_001"]["30"][key]["ci95"] is None
    scores = tables["sets"]["match_006"]["scores"]
    share = [
        scores[n][key] - scores[n]["generation/end/mpjpe_teacher_shape_mm"]
        for n in ("30", "20")
    ]
    row = found["shape_share"]["match_006"]
    assert row["mean"] == pytest.approx(share[0] - share[1])
    percent = 100 * row["mean"] / scores["20"][key]
    assert row["percent_of_reference"] == pytest.approx(percent)
    text = (directory / "details.md").read_text()
    assert f"| 006 | {curve_tables.signed(row, 2)} | {percent:+.2f}% |" in text


def test_a_signed_cell_scales_the_interval_and_marks_it():
    row = dict(mean=-0.02, ci95=[-0.031, -0.01], rallies=5)
    assert curve_tables.signed(row, 1, 100) == "**-2.0 [-3.1, -1.0]**"
    assert curve_tables.signed(row | dict(ci95=[-0.03, 0.01]), 2) == (
        "-0.02 [-0.03, +0.01]"
    )
    assert curve_tables.signed(row | dict(ci95=None), 2) == "-0.02 [+nan, +nan]"
    assert curve_tables.signed(dict(mean=None, ci95=None), 2) == "–"


def test_nothing_is_measured_with_other_weights(trained):
    count = 10

    def refused(message, error=ValueError):
        nonlocal count
        count += 1
        name = f"20261230T0000{count}Z-00ab"
        with pytest.raises(error, match=message):
            trained.start(name, "curves", NAME, RUN)
        output = trained.runs / name / "result-files"
        assert not (output / "views.jsonl").exists()

    ten, twenty = trained.files[10], trained.files[20]
    aside = ten.with_name("aside")
    # The files changed places after the plan, and then the plan has them wrong.
    for a, b in ((ten, aside), (twenty, ten), (aside, twenty)):
        a.rename(b)
    refused("step-10.ckpt: .* not ")
    trained.write()
    refused("step-10.ckpt: {'step': 20")
    for a, b in ((ten, aside), (twenty, ten), (aside, twenty)):
        a.rename(b)
    weights = trained.write()
    weights[0]["taken_from"] = "0" * 64
    trained.write(weights=weights)
    refused("step-10.ckpt: {'taken_from'")
    trained.write(commit="other")
    refused("another commit or log")
    trained.write(log_sha256="0" * 64)
    refused("another commit or log")
    trained.write(training="20261229T000009Z-00ab")
    refused("The kept weights are those of 20261229T000009Z-00ab")
    trained.write()
    twenty.rename(aside)
    refused("after 20", FileNotFoundError)
    aside.rename(twenty)
    curves.TAUGHT["taught_others"] = dict(match_002=7)
    refused("match_002 has 6 clips to train, not 7")


def test_the_interval_is_that_of_the_other_tables():
    x = np.random.default_rng(0).normal(size=37)
    assert interval(x) == pytest.approx(interval95(x), abs=1e-12)
    assert interval(x[:1]) is None


def test_the_tables_say_how_the_parts_go_into_the_whole_loss():
    cfg = scope_of(NAME).cfg
    note = next(n for n in curve_tables.NOTES if n.startswith("損失の成分は"))
    assert f"体型だけが {cfg.static_weight:g} 倍" in note
    assert f"{cfg.projection_weight:g} 倍と {cfg.fk_weight:g} 倍で入る" in note


UP, DOWN, BOTH = ([0.1, 0.3], [-0.3, -0.1], [-0.1, 0.3])


def changes(**others):
    """The sets as (a) and (e) want them, but for ``others``, by set and number."""
    times = {t: UP if t >= 0.5 else BOTH for t in curves.TIMES}
    generated = {
        f"generation/{step}/{key}": BOTH for step in ("first", "end") for key in PRIMARY
    }
    errors = {
        key_of("raw", name, "error", key, t): BOTH
        for name in ("first", "second")
        for key in PRIMARY
        for t in curve_tables.LATE
    }

    def losses(late, mean):
        return {
            key_of("raw", name, "loss", "total", t): late.get(t, mean)
            for name in ("first", "second")
            for t in (*curves.TIMES, MEAN)
        }

    val = generated | errors | losses(times | {0.0: DOWN}, UP)
    taught = {k: DOWN for k in generated} | errors | losses({}, DOWN)
    sets = {VAL: val} | {part: dict(taught) for part in TAUGHT}
    for place, value in others.items():
        part, key = place.split(":")
        assert key in sets[part]
        sets[part][key] = value
    return {
        part: dict(
            differences={
                LAST: {
                    k: dict(mean=sum(ci) / 2, ci95=ci, rallies=9)
                    for k, ci in found.items()
                }
            }
        )
        for part, found in sets.items()
    }


def test_the_verdicts_follow_the_registered_rules():
    assert (REFERENCE, LAST) == ("20000", "50000")
    found = decide(changes())
    assert found["a"]["holds"] and found["e"]["holds"]
    late = found["late_times"]
    assert [(r["prediction"], r["time"]) for r in late[VAL]] == [
        (name, t) for name in ("first", "second") for t in (0.5, 0.75, 0.9)
    ]
    assert all(r["worse_errors"] == [] for r in late[VAL])
    assert late[TAUGHT[0]] == late[TAUGHT[1]] == []
    second, first = (
        f"{VAL}:{key_of('raw', name, 'loss', 'total', MEAN)}"
        for name in ("second", "first")
    )
    # One of the two predictions is enough on the views that watched, not on the taught.
    assert decide(changes(**{second: BOTH}))["a"]["holds"]
    assert not decide(changes(**{second: BOTH, first: DOWN}))["a"]["holds"]
    for key in (
        f"{TAUGHT[1]}:generation/end/mpjpe_mm",
        f"{TAUGHT[0]}:{key_of('raw', 'second', 'loss', 'total', MEAN)}",
    ):
        found = decide(changes(**{key: BOTH}))
        assert not found["a"]["holds"] and found["e"]["holds"], key
    for key, value in (
        (f"{VAL}:{key_of('raw', 'first', 'loss', 'total', 0.0)}", UP),
        (f"{VAL}:{key_of('raw', 'first', 'loss', 'total', 0.75)}", BOTH),
        (f"{VAL}:generation/first/pelvis_m", UP),
    ):
        found = decide(changes(**{key: value}))
        assert not found["e"]["holds"] and found["a"]["holds"], key
    seen = f"{VAL}:{key_of('raw', 'first', 'error', 'pelvis_m', 0.9)}"
    rows = decide(changes(**{seen: UP}))["late_times"][VAL]
    assert [r["worse_errors"] for r in rows] == [[], [], ["pelvis_m"], [], [], []]
