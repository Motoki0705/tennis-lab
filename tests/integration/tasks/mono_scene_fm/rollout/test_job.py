"""The jobs of E038 from their command line to their files, on the small server of E035."""

from contextlib import nullcontext
from functools import partial
from pathlib import Path

import pytest

from src.tasks.mono_scene_fm.allmatch import job as check
from src.tasks.mono_scene_fm.allmatch import placement
from src.tasks.mono_scene_fm.rollout import job, study, timing
from src.tasks.mono_scene_fm.rollout.config import NAME, TRIAL
from src.tasks.mono_scene_fm.rollout.feet import POINTS
from src.tasks.mono_scene_fm.rollout.foot_teacher import VERSION
from src.tasks.mono_scene_fm.rollout.tables import Tables
from src.tasks.mono_scene_fm.training import pinned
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
from tests.support.tasks.mono_scene_fm.rollout import StickSoles, tiny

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
