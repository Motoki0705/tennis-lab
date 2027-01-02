"""The jobs of E038 from their command line to their files, on the small server of E035."""

import json
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import pytest
import torch

from src.tasks.mono_scene_fm.allmatch import job as check
from src.tasks.mono_scene_fm.allmatch import placement
from src.tasks.mono_scene_fm.rollout import job, study, timing
from src.tasks.mono_scene_fm.rollout.config import NAME, PILOT, TRIAL
from src.tasks.mono_scene_fm.rollout.feet import POINTS
from src.tasks.mono_scene_fm.rollout.foot_teacher import VERSION
from src.tasks.mono_scene_fm.rollout.tables import Tables
from src.tasks.mono_scene_fm.selfcorrect.run import read as reading
from src.tasks.mono_scene_fm.training import pinned
from src.tasks.mono_scene_fm.training.saving import LAST
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json
from tests.integration.tasks.mono_scene_fm import test_allmatch_training as small
from tests.integration.tasks.mono_scene_fm.selfcorrect import test_job as earlier
from tests.integration.tasks.mono_scene_fm.selfcorrect.test_job import (
    FLIPPED,
    PLAIN,
    RUN,
    convert,
    host,
    lines,
    read,
    world,
)
from tests.support.tasks.mono_scene_fm.rollout import StickSoles, decided, tiny
from tests.support.tasks.mono_scene_fm.selfcorrect import CPU

__all__ = ["host", "world"]  # the fixtures


def write_feet(path: Path, source) -> str:
    """Every left foot stands, and every right one is in the air. Returns the digest."""
    clips = {}
    for row in source.rows:
        last = 4 * row["frames"]
        slots = range(0, 4, 3 - row["players_per_side"])
        feet = dict(left=[f"0-{last} still {next(iter(POINTS))}"], right=[f"0-{last} air"])
        clips[row["clip"]] = dict(
            frames=last + 1,
            players={str(slot): feet for slot in slots},
            floor=[0.0] * 4,
            floor_mirrored=[0.0] * 4,
        )
    points = {name: list(pair) for name, pair in POINTS.items()}
    inputs = dict(inputs_sha256=source.manifest_sha, points=points)
    save_json(dict(version=VERSION, **inputs, clips=clips), path)
    return file_sha256(path)


@pytest.fixture
def server(host, tmp_path, monkeypatch):
    """With the codes of the grids, both tables and a small E038."""
    convert(host, tmp_path)
    source, root = host.world.source, host.world.root / "v1"
    cfg = tiny(
        features=small.SPEC.model_copy(update=dict(version=PLAIN)).model_dump(),
        flipped=FLIPPED,
        checkpoint_every=10,
        validate_every=10,
    )
    contacts = file_sha256(root / "events.json")
    cfg = cfg.model_copy(
        update=dict(
            events=cfg.events.model_copy(update=dict(table_sha256=contacts)),
            feet=cfg.feet.model_copy(
                update=dict(table_sha256=write_feet(root / "feet.json", source))
            ),
        )
    )
    # Some codes are in RAM, and others stay on the disk.
    room = pinned.private_bytes(1) + 40 * small.PATCH + job.job.BESIDE_THE_GRIDS
    draw = earlier.Encoder.__call__
    for where, name, value in (
        (study, "load", lambda name=NAME: cfg),
        (study, "TRIAL_RAM", room),
        (study, "with_soles", lambda files, *_: Tables(files, StickSoles())),
        (job.job, "job_memory", lambda: (room + placement.HEADROOM, float("inf"))),
        (job, "spawn_and_join", small.in_this_process),
        (job, "time_updates", partial(timing.time_updates, updates=3, repeats=2)),
        (timing, "PERIODS", (1, 7, 15)),
        # A CPU has no fast attention whose keys are wider than its values.
        *((x, "sdpa_kernel", lambda _: nullcontext()) for x in (job, job.job, check)),
        # The estimate of E038 is drawn with its marks.
        (earlier.Encoder, "__call__", lambda self, *a: draw(self, *a[:4])),
    ):
        monkeypatch.setattr(where, name, value)

    def start(run, *arguments):
        monkeypatch.setattr(earlier.job, "main", job.main)
        return host.start(run, *arguments)

    host.cfg, host.begin = cfg, start
    return host


def test_the_check_tries_all_of_it_and_leaves_no_weights(server):
    output = server.begin(RUN, "check")
    report = read(output / check.REPORT)
    assert report["passed"] and not report["recovery"]["failed"]
    timed = read(output / "timing/timing.json")
    assert timed["run"]["all"]["updates"] == 20
    assert {r["case"] for r in timed["cases"]} == set(timing.CASES)
    assert len(lines(output / "timing/rows.jsonl")) == len(timed["rows"])
    assert "timing" in server.published
    summary = read(output / "summary.json")
    assert summary["experiment"] == TRIAL
    trained = lines(output / "logs/version_0/metrics.jsonl")
    assert len(trained) == 80
    kinds = [
        {d["kind"] + "_drawn" * d["visual"] for d in row["draws"]} for row in trained
    ]
    # In the order of the run: no rollouts, then also these, and at last with drawings.
    assert set.union(*kinds[:16]) == {"first", "basic"}
    assert set.union(*kinds[16:48]) == {"first", "basic", "rollout"}
    assert "rollout_drawn" in set.union(*kinds[48:])
    assert {row["flipped"] for row in trained} == {True, False}
    assert 0 < sum("disk_bytes" in row for row in trained) < len(trained)
    assert not list(output.rglob("*.ckpt"))


def test_the_pilot_gives_the_weights_and_keeps_its_own_to_itself(server, monkeypatch):
    """Its last checkpoint gives the weights of the losses, and two on the way tell whether
    the ratios have settled. Nothing else can go on with them."""
    cfg = server.cfg
    small = dict(updates=20, warmup_updates=2, rollout_rise=(20, 24), visual_after=28)
    few = dict(checkpoint_every=5, validate_every=10)
    first = cfg.model_copy(update=small | few | dict(name=PILOT, draws_of=PILOT))
    monkeypatch.setattr(study, "load", lambda name=NAME: dict(zip(
        (NAME, PILOT), (cfg, first), strict=True
    ))[name])
    monkeypatch.setattr(job, "VIEWS", 2)
    reports: list[str] = []  # as they were while the job ran
    write = job.save_json_atomic

    def kept_too(report, path):
        written = write(report, path)
        if path.name == "gradients.json":
            reports.append(path.read_text())
        return written

    monkeypatch.setattr(job, "save_json_atomic", kept_too)
    output = server.begin(RUN, "pilot")
    summary = read(output / "summary.json")
    assert summary["experiment"] == PILOT
    trained = lines(output / "logs/version_0/metrics.jsonl")
    assert len(trained) == 20
    assert {d["kind"] for row in trained for d in row["draws"]} == {"first", "basic"}

    report = read(output / "gradients/gradients.json")
    assert report["source_run"] == RUN
    measured = [(m["look"], m["step"]) for m in report["measured"]]
    assert measured == [
        *(("run", 20), ("settled", 20), ("basic", 20), ("drawn", 20)),
        *(("settled", 5), ("settled", 10)),
    ]
    for look, step in measured:
        rows = lines(output / f"gradients/{look}-{step}.jsonl")
        assert len(rows) == next(
            m["draws"] for m in report["measured"] if (m["look"], m["step"]) == (look, step)
        )
    assert {m["averaged_weights"] for m in report["measured"]} == {"ema 0.999"}
    # Whoever waits for the weights needs the first of them and not the end of the job.
    early = json.loads(reports[0])
    assert [(m["look"], m["step"]) for m in early["measured"]] == measured[:1]
    for key in ("config", "weights", "settings"):
        assert early[key] == report[key]
    last = lines(output / "gradients/run-20.jsonl")
    assert report["settings"]["nll_weight"] == report["weights"]["nll"]["weight"] > 0
    assert report["weights"]["nll"]["draws"] == len(last) == 2 * cfg.draws
    assert {v["name"] for v in report["views"]} == {r["name"] for r in last}
    learned = {Path(r["file"]).stem for r in server.world.source.rows if r["split"] == "train"}
    assert {v["name"] for v in report["views"]} <= learned
    for m in report["measured"]:
        points = {(r["part"], r["kind"]) for r in m["calibration"]}
        assert points == {(p, k) for p in ("ball", "joints") for k in ("image", "depth")}

    kept = output.parent / study.KEPT
    assert {p.name for p in kept.iterdir()} == {
        f"step-{i}.ckpt" for i in (5, 10, 15, 20)
    }
    assert not any("kept" in name for name in server.published)
    with pytest.raises(ValueError, match="another \\['config'\\]"):
        reading(kept / "step-20.ckpt", cfg, report["dataset"], CPU)

    # The measurement alone, once more.
    again = server.begin("20270102T010203Z-ab12", "gradients", RUN)
    assert read(again / "gradients/gradients.json")["settings"] == report["settings"]
    with pytest.raises(SystemExit, match="the gradients: exit code 1"):
        server.begin("20270103T010203Z-ab12", "gradients", "20270102T010203Z-ab12")
    assert "failed.json" in server.published


def test_a_pilot_that_goes_on_has_the_checkpoints_of_its_first_part(
    tmp_path, monkeypatch
):
    """Of a run that has ended after update 5000, for the measurement at its own end."""
    earlier_one, output = tmp_path / RUN, tmp_path / "20270102T010203Z-ab12/result-files"
    for directory in (earlier_one / study.KEPT, output):
        directory.mkdir(parents=True)
    for step in (2500, 5000):
        study.kept_file(earlier_one, step).write_text(str(step))
    asked = []
    monkeypatch.setenv("TENNIS_MEIJI_IA_OUTPUT_DIR", str(output))
    monkeypatch.setattr(job.job, "training", lambda *a: asked.append(a[1:3]))
    monkeypatch.setattr(job, "measured", lambda *a: asked.append(a))
    job.pilot(output, RUN)
    (training, resumed), measured = asked
    assert (training.name, resumed) == (PILOT, RUN)
    assert measured == (output, output.parent.name)
    assert [
        study.kept_file(output.parent, step).read_text() for step in (2500, 5000)
    ] == ["2500", "5000"]


def test_the_run_goes_on_from_the_files_of_another_job(server, monkeypatch):
    """Its rollouts begin to rise at update 10, and it draws from 21 on. There it stops."""
    cfg = decided(server.cfg).model_copy(
        update=dict(
            events=server.cfg.events,
            feet=server.cfg.feet,
            updates=30,
            rollout_rise=(10, 20),
            visual_after=20,
        )
    )
    monkeypatch.setattr(study, "load", lambda name=NAME: cfg)
    whole = server.begin(RUN, "train")
    last = torch.load(whole / LAST, weights_only=True)
    steps = (10, 20, 30)
    assert all(study.kept_file(whole.parent, step).is_file() for step in steps)
    earlier.stopped_at(20, whole)
    study.kept_file(whole.parent, 30).unlink()
    other = server.begin("20270102T010203Z-ab12", "train", "--resume", RUN)
    earlier.assert_same(torch.load(other / LAST, weights_only=True), last)
    assert all(study.kept_file(other.parent, step).is_file() for step in steps)
    summary = read(other / "summary.json")
    assert summary["experiment"] == NAME and summary["source_run"] == RUN


def test_the_run_waits_for_its_weights(server, monkeypatch):
    still_open = server.cfg.model_copy(update=dict(undecided=("nll_weight",)))
    monkeypatch.setattr(study, "load", lambda name=NAME: still_open)
    # Before it reads anything of the grids, which takes an hour on the server.
    monkeypatch.setattr(job.job, "open_grids", lambda *_: pytest.fail("read"))
    with pytest.raises(ValueError, match="not decided: nll_weight"):
        server.begin(RUN, "train")
