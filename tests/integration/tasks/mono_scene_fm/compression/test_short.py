"""Three short trainings in one job, from the run that they go on from to the scores."""

import copy
import json
import shutil

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from src.tasks.mono_scene_fm.compression import (
    fixed,
    fixed_tables,
    restored,
    short,
    short_tables,
)
from src.tasks.mono_scene_fm.selfcorrect import job
from src.tasks.mono_scene_fm.selfcorrect.config import NAME
from src.tasks.mono_scene_fm.selfcorrect.score import GEOMETRY_ONLY, REGISTERED
from src.tasks.mono_scene_fm.training.saving import LOG
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import load_json, save_json
from tests.integration.tasks.mono_scene_fm.selfcorrect.test_job import (
    RUN,
    host,
    lines,
    world,
)

__all__ = ["host", "world"]  # the fixtures
UPDATES = 20
SEGMENTS = (
    short.Segment("basic", 0, 9, 4, (GEOMETRY_ONLY,), 4),
    short.Segment("visual", UPDATES, 8, None, (GEOMETRY_ONLY, REGISTERED), 4),
)


def decoded(name, grid, steps=None):
    """Here Q1 loses nothing, and Qf a lot. The grids have other sizes than the real."""
    if name == "Q1":
        return grid.clone()
    if name == "Qf":
        rng = torch.Generator().manual_seed(1)
        noise = torch.randn(grid.shape, generator=rng)
        return (grid.float() * (1 + 0.2 * noise)).bfloat16()
    return restored.restored(name, grid, steps)


@pytest.fixture
def start(host, tmp_path):
    """The run of E035 with one of its weights kept, and the way to go on from it."""
    host.patch.setattr(job, "check_first", lambda *_: dict(passed=True))
    output = host.start(RUN, "train", NAME)
    (path,) = [
        p
        for p in output.rglob("resume-*.ckpt")
        if torch.load(p, weights_only=True)["step"] == UPDATES
    ]
    kept = job.kept_at(RUN, UPDATES)
    kept.parent.mkdir(parents=True)
    shutil.copy(path, kept)
    for name, value in dict(
        UPDATES=UPDATES,
        SEGMENTS=SEGMENTS,
        WEIGHTS_SHA256=file_sha256(kept),
        LOG_SHA256=file_sha256(output / LOG),
        LOOK_EVERY=2,
        restored=decoded,
        gpu_device=lambda: torch.device("cpu"),
        Body=job.Body,
        SharedDisk=job.SharedDisk,
    ).items():
        host.patch.setattr(short, name, value)
    host.patch.setattr(fixed, "restored", decoded)

    def run(name, number=0, *options):
        with host.patch.context() as patch:
            patch.setattr(job, "main", short.main)
            return host.start(f"2027010{number + 1}T000000Z-00ab", RUN, name, *options)

    host.run, host.trained = run, output
    return host


def updates(output, segment, label):
    return lines(output / segment / label / short.METRICS)


def its_own(row):
    """Without what depends on the clock, and without who and where it was."""
    return {
        k: v
        for k, v in row.items()
        if "seconds" not in k
        and k not in ("weights_apart", "weights_moved", "label", "disk_reads_ahead")
    } | dict(of_the_log=None)


def scores(output, segment, label, sampler):
    (row,) = lines(output / segment / label / sampler.name / short.VIEWS)
    return {k: v for k, v in row.items() if k != "seconds"}


def test_the_same_features_train_the_same_weights(start):
    output = start.run("Q1", 0, "--mb-per-s", "90")
    summary = load_json(output / "summary.json")
    assert summary["disk"]["limit_mb_per_s"] == 90 and summary["seconds"] > 0
    assert summary["segments"].keys() == {"basic", "visual"}
    log = lines(start.trained / LOG)
    weights = output.parent / short.SAVED
    for segment in SEGMENTS:
        usual, other, same = (
            updates(output, segment.name, x) for x in ("Q0", "Q0-seed", "Q1")
        )
        assert [r["step"] for r in usual] == [
            segment.start + i + 1 for i in range(segment.updates)
        ]
        # Nothing but the features differs, and here they do not.
        assert [*map(its_own, usual)] == [*map(its_own, same)]
        assert all(r["weights_apart"] == 0 for r in same if "weights_apart" in r)
        # The other seed has the same views, and no draw in common.
        for key in ("step", "name", "flipped", "frames", "learning_rate"):
            assert [r[key] for r in other] == [r[key] for r in usual]
        assert all(a["draws"] != b["draws"] for a, b in zip(usual, other, strict=True))
        assert usual[0]["train"] != other[0]["train"]
        looks = [r["step"] - segment.start for r in other if "weights_apart" in r]
        assert looks == [1, *range(2, segment.updates + 1, 2)]
        assert all(r["weights_apart"] > 0 for r in other if "weights_apart" in r)
        mine, its, another = (
            load_file(weights / segment.name / f"{x}.safetensors")
            for x in ("Q0", "Q1", "Q0-seed")
        )
        assert all(torch.equal(mine[k], its[k]) for k in mine)
        assert any(not torch.equal(mine[k], another[k]) for k in mine)
        for sampler in segment.samplers:
            found = scores(output, segment.name, "Q0", sampler)
            assert found == scores(output, segment.name, "Q1", sampler)
            assert found == scores(output, segment.name, "Q1-on-Q0", sampler)
            assert found != scores(output, segment.name, "Q0-seed", sampler)

    # Before them, all three have tried the first update of the last segment, and the
    # longest one that draws.
    tried = lines(output / short.REHEARSAL)
    assert [(r["label"], r["step"]) for r in tried] == [
        (x, UPDATES + i) for i in (1, 2) for x in ("Q0", "Q0-seed", "Q1")
    ]
    assert its_own(tried[0]) == its_own(updates(output, "visual", "Q0")[0])
    assert tried[0]["of_the_log"]["same_bits"]
    assert tried[3]["redrawn"] and tried[5]["redrawn"]
    drawn = [r["frames"] for r in log[UPDATES + 1 : UPDATES + 8] if r["redrawn"]]
    assert tried[3]["frames"] == max(drawn) and "of_the_log" not in tried[3]
    assert summary["rehearsal"]["seconds"] > 0 and summary["rehearsal"]["memory"]

    basic, visual = (updates(output, s.name, "Q0") for s in SEGMENTS)
    # The first four views of the run, and then none but these, in its order.
    first = [(r["name"], r["flipped"]) for r in log[:4]]
    assert [(r["name"], r["flipped"]) for r in basic[:4]] == first
    assert len({*first}) == 4 and sorted(
        (r["name"], r["flipped"]) for r in basic[4:8]
    ) == sorted(first)
    assert not any(r["redrawn"] for r in basic)
    assert basic[0]["of_the_log"]["same_bits"] and "of_the_log" not in basic[1]
    # After the checkpoint, these are the updates of the run itself, to the last bit.
    assert any(r["redrawn"] for r in visual)
    for row, old in zip(visual, log[UPDATES:], strict=False):
        assert row["of_the_log"] == dict(
            other=[], loss=old["train"]["total"], relative=0, same_bits=True
        )
    looks = lines(output / "visual" / short.LOSSES)
    assert [r["step"] for r in looks] == [20, 24, 28]
    assert looks[0]["of_the_log"] == log[UPDATES - 1]["val"]
    assert all(v == looks[0]["of_the_log"] for v in looks[0]["losses"].values())
    assert [r["step"] for r in lines(output / "basic" / short.LOSSES)] == [4, 8, 9]
    # Where the last segment began is scored without a drawing.
    began = scores(output, "visual", "Q0-start", GEOMETRY_ONLY)
    assert began != scores(output, "visual", "Q0", GEOMETRY_ONLY)
    assert not (output / "visual" / "Q0-start" / REGISTERED.name).exists()


def eleven_clips(output, folder):
    """That are the one of this world, with errors of their own."""
    shutil.copytree(output, folder)
    worse = np.linspace(0.01, 0.04, 11)  # metres
    for path in folder.rglob(short.VIEWS):
        (row,) = lines(path)
        found = []
        for i in range(11):
            new = copy.deepcopy(row) | dict(clip=f"clip_{i:03d}")
            if path.parts[-3] == "Q0-seed":
                new["metrics"]["ball_m"] += worse[i]
            if path.parts[-3] == "Qf":
                new["metrics"]["ball_m"] = scores_of_q0(path) + 0.9 * worse[i]
            found.append(json.dumps(new))
        path.write_text("\n".join(found) + "\n")
    return folder


def scores_of_q0(path):
    beside = path.parents[2] / "Q0" / path.parts[-2] / short.VIEWS
    return lines(beside)[0]["metrics"]["ball_m"]


def the_tables_read_it(start, output, folder):
    whole = eleven_clips(output, folder)
    with pytest.raises(ValueError, match="11 views of 11 clips"):
        short_tables.summarize(whole)
    start.patch.setitem(fixed_tables.SIZES, "match_001", (11, 11))
    path = whole / "visual" / "Qf" / short.METRICS
    rows = lines(path)
    for i, (row, usual) in enumerate(
        zip(rows, lines(whole / "visual" / "Q0" / short.METRICS), strict=True)
    ):
        row["train"]["total"] = usual["train"]["total"] * (1.01 if i else 1.02)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = short_tables.summarize(whole)
    for planned in SEGMENTS:
        segment = result["segments"][planned.name]
        assert segment["decided_by"] == planned.samplers[-1].name
        its = segment["scores"][segment["decided_by"]]["differences"]
        assert its["Qf"]["ball_m"]["mean"] == pytest.approx(0.0225)
        log = segment["log"]
        assert log["same_bits"] == log["updates"] == (8 if planned.start else 1)
        assert log["same_loss"] == log["updates"] and log["median_relative"] == 0
        # Of the last segment alone, see above. In the other only the first one counts.
        its = 0.01 if planned.start else 0
        assert log["scheme"] == pytest.approx(dict(largest=2 * its, median=its))
        assert log["val_same"] == ([True] if planned.start else [])
        for parts in segment["losses"].values():
            assert parts[0]["updates"][0] == planned.start + 1
            assert parts[-1]["updates"][1] == planned.start + planned.updates
            assert all(part["seed"]["size"] > 0 for part in parts)
        assert segment["weights"][-1]["scheme"] > 0
    began = result["segments"]["visual"]["scores"][GEOMETRY_ONLY.name]
    assert "Q0-start" in began["differences"] and "Qf-on-Q0" in began["errors"]
    text = short_tables.markdown(result)
    assert "区間 1 基本 FM（1〜9 更新）" in text
    assert (
        "区間 2 描き直しの更新（21〜28 更新）" in text
        and "始めの val の損失も同じ" in text
    )

    assert "最後まで終わっていない" not in text

    # A job may end during the last generations, which are only for reference.
    shutil.rmtree(whole / "visual" / "Qf-on-Q0" / REGISTERED.name)
    with pytest.raises(FileNotFoundError):
        short_tables.summarize(whole)
    summary = load_json(whole / "summary.json")
    del summary["segments"]["visual"]["all"], summary["seconds"]
    save_json(summary, whole / "summary.json")
    early = short_tables.summarize(whole)
    assert early["passed"] == result["passed"]
    assert "最後まで終わっていない" in short_tables.markdown(early)
    # After its first segment it has a result, but no decision.
    del summary["segments"]["visual"]
    save_json(summary, whole / "summary.json")
    half = short_tables.summarize(whole)
    assert half["passed"] is None and half["segments"].keys() == {"basic"}
    assert "まだ決められない" in short_tables.markdown(half)
    # All three trained on the same views, or there is nothing to compare.
    path = whole / "basic" / "Qf" / short.METRICS
    path.write_text(path.read_text().replace('"flipped": true', '"flipped": false', 1))
    with pytest.raises(ValueError, match="another \\['flipped'\\]"):
        short_tables.summarize(whole)


def test_other_features_change_the_training(start, tmp_path):
    output = start.run("Qf")
    for segment in SEGMENTS:
        usual, other = (updates(output, segment.name, x) for x in ("Q0", "Qf"))
        assert [r["draws"] for r in usual] == [r["draws"] for r in other]
        changed = [a["train"] != b["train"] for a, b in zip(usual, other, strict=True)]
        # The first layers that read the video add nothing at the first weights of all.
        assert changed[0] == (segment.name == "visual") and all(changed[3:])
        its = [
            scores(output, segment.name, x, GEOMETRY_ONLY)
            for x in ("Q0", "Qf", "Qf-on-Q0")
        ]
        assert its[0] != its[1] != its[2] != its[0]
    the_tables_read_it(start, output, tmp_path / "eleven")

    # A training that breaks down says which one it was, and the others stop with it.
    def broken(name, grid, steps=None):
        return grid * float("nan") if name == "Qf" else grid

    start.patch.setattr(short, "restored", broken)
    with pytest.raises((FloatingPointError, RuntimeError, ValueError)) as caught:
        start.run("Qf", 1)
    assert "In the training of Qf" in caught.value.__notes__


def test_what_does_not_go_on_from_the_run_stops(start):
    for name in ("Q0", "Q9", "QL-zstd1-bytes-channel"):
        with pytest.raises((SystemExit, ValueError)):
            start.run(name, 1)
        shutil.rmtree(start.runs / "20270102T000000Z-00ab")
    with pytest.raises(SystemExit):
        start.run("Q1", 2, "--mb-per-s", "151")

    # The first update has to be that of the run. Nothing is trained before the one of
    # the last segment was tried.
    path = start.trained / LOG
    text = path.read_text()
    rows = text.splitlines()
    rows[UPDATES] = rows[UPDATES].replace('"total": ', '"total": 1', 1)
    path.write_text("\n".join(rows) + "\n")
    start.patch.setattr(short, "LOG_SHA256", file_sha256(path))
    with pytest.raises(ValueError, match="The first update is not that of E035"):
        start.run("Q1", 6)
    output = start.runs / "20270107T000000Z-00ab" / "result-files"
    assert len(lines(output / short.REHEARSAL)) == 3
    assert not (output / "basic").exists()
    path.write_text(text.replace('"total": ', '"total": 1', 1))
    with pytest.raises(ValueError, match="SHA-256"):
        start.run("Q1", 3)
    start.patch.setattr(short, "LOG_SHA256", file_sha256(path))
    with pytest.raises(ValueError, match="The first update is not that of E035"):
        start.run("Q1", 4)
    assert (start.runs / "20270105T000000Z-00ab" / "result-files" / "basic").exists()
    path.write_text(text)
    start.patch.setattr(short, "LOG_SHA256", file_sha256(path))
    start.patch.setattr(short, "WEIGHTS_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="step-20.ckpt"):
        start.run("Q1", 5)
