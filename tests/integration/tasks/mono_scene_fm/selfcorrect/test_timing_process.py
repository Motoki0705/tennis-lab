"""The trial of ``waiting.real`` on a GPU, with processes of its own as in the job.

The RAM and the buffers are registered, and the copies have their stream. Only the files,
the network, the encoder with its renderer and the body are small ones.
"""

import json
import math
import time
from pathlib import Path
from typing import Any

import pytest
import torch

from src.tasks.mono_scene_fm.redraw import film
from src.tasks.mono_scene_fm.redraw.film import Film, Frames
from src.tasks.mono_scene_fm.scripts import flow
from src.tasks.mono_scene_fm.selfcorrect import job
from src.tasks.mono_scene_fm.selfcorrect.run import Parts
from src.tasks.mono_scene_fm.training import pinned
from src.tasks.mono_scene_fm.training.placement import spawn_and_join
from src.tasks.mono_scene_fm.waiting import real
from tests.integration.tasks.mono_scene_fm import test_allmatch_training as small
from tests.integration.tasks.mono_scene_fm.selfcorrect.test_job import (
    Encoder,
    config,
    host,
    world,
)
from tests.support.tasks.mono_scene_fm.selfcorrect import Sticks

__all__ = ["host", "world"]  # fixtures
# As they are before the fixtures replace them.
CUDA = {
    name: getattr(torch.cuda, name)
    for name in (
        "cudart",
        "synchronize",
        "mem_get_info",
        "get_device_name",
        "get_device_properties",
    )
}


def child(
    source: Any, nfs: Path, device: torch.device, target: Any, *args: Any
) -> None:
    """The process of a window, which has none of the replacements of its parent."""
    torch.set_num_threads(1)

    def parts(
        identity: Any, where: torch.device, disk: Any, visual: bool = True
    ) -> Parts:
        encoder = Encoder()
        encoder.pattern = encoder.pattern.to(where)
        frames = Frames(source, nfs / film.VERSION)
        assert frames.identity() == identity["frames"] and where == device
        return Parts(
            Sticks().to(where),
            encoder if visual else job.nothing_is_drawn,
            lambda rows: Film(frames, rows, disk, where),
            job.nothing_is_drawn,
        )

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(flow, "gpu_device", lambda: device)
        patch.setattr(real, "load", config)
        patch.setattr(real, "open_parts", parts)
        target(*args)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_trial_goes_the_whole_way(host, tmp_path, monkeypatch):
    device = torch.device("cuda", 0)
    for name, value in CUDA.items():
        monkeypatch.setattr(torch.cuda, name, value)
    monkeypatch.setattr(flow, "gpu_device", lambda: device)
    output = tmp_path / "run/result-files"
    output.mkdir(parents=True)
    monkeypatch.setenv("TENNIS_MEIJI_IA_OUTPUT_DIR", str(output))
    monkeypatch.setattr("sys.argv", ["real", "Q1", "--trial"])

    def spawn(target, *args):
        nfs = host.world.root / "nfs"
        return spawn_and_join(child, host.world.source, nfs, device, target, *args)

    trial, _ = real.TrialViews(
        host.world.root / "v1", host.world.source
    ).training_rows()
    assert len(trial) == 6 and len({row["clip"] for row in trial}) == 3
    codes = 17 / 32 * sum((row["frames"] + 1) // 2 * small.PATCH for row in trial)
    for name, value in dict(
        # Not enough for all codes, and for fewer of the grids in BF16.
        TRIAL=real.TRIAL._replace(room=0.9 * codes, mb_per_s=1e6),
        load=config,
        versions=job.versions,
        commit=job.commit,
        spawn_and_join=spawn,
        job_memory=lambda: (pinned.JOB_BYTES, math.inf),
        job_end=lambda: time.time() + 900,
    ).items():
        monkeypatch.setattr(real, name, value)
    real.main()

    summary = json.loads((output / "summary.json").read_text())
    assert summary["trial"]
    windows = summary["windows"]
    assert windows.pop("too long")["left_out"] == "no time"
    assert [w["returncode"] for w in windows.values()] == [0, 0]
    rows = [json.loads(x) for x in (output / real.ROWS).read_text().splitlines()]
    assert len(rows) == 2 * 4 * 6
    assert {r["redrawn"] for r in rows if r["window"] == "undrawn"} == {False}
    assert any(r["redrawn"] for r in rows if r["window"] == "drawn")
    for scheme in ("BF16", "Q1"):
        mine = [row for row in rows if row["kind"] == scheme]
        assert {"disk_bytes" in row for row in mine} == {True, False}
        assert {"decode_seconds" in row for row in mine} == {scheme == "Q1"}
        assert all(row["peak_allocated"] > 0 for row in mine)
    turns = json.loads((output / "drawn.json").read_text())["turns"]
    assert [t["kind"] for t in turns] == ["BF16", "Q1", "Q1", "BF16"]
    assert json.loads((output / "decoding.json").read_text())["schemes"].keys() == {
        "Q1",
        "Q2",
    }
    # The codes were there for the trial alone.
    assert [path.name for path in output.parent.iterdir()] == [output.name]
