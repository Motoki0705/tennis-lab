"""Every kind of update and of generation of E038 once, on a GPU of 16 GB and with the real
drawing, its encoder, the bodies and the videos.

Tells whether all of it works there and what it takes, and nothing about the method: the
weights are the first ones and some updates, and go away. The views are those of which the
videos are at hand, see ``selfcorrect.local``. They belong to the validation, and nothing
is chosen from them.

    rows.jsonl      an update of every kind with one draw, which has to fit, and then with
                    the draws of the run. That may be too large here
    summary.json    the same by kind, and sixteen steps of the sampler in three ways
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import torch
from torch import Tensor
from torch.nn.attention import sdpa_kernel

from src.utils.io import save_json_atomic

from ..features.inputs import Row
from ..features.store import example_key
from ..redraw.film import VERSION as FRAMES
from ..selfcorrect import job
from ..selfcorrect.data import Views
from ..selfcorrect.local import Videos
from ..selfcorrect.run import Parts
from ..selfcorrect.timing import training_views
from ..training.data import Example, statistics
from ..training.runner import weights_finite
from .config import load
from .tables import open_tables
from .timing import CASES, Trial, by_case, plan_of, time_sampler

VIEWS = "match_001-clip_063-cam1", "match_001-clip_045-cam1"  # the shortest two


class Encoded:
    """The features that the encoder of the drawings makes of the videos, and these."""

    def __init__(self, parts: Parts, source: Videos):
        self.redraw, self.encode, self.source = parts.redraw, parts.encode, source
        self.features: dict[str, Tensor] = {}

    def of(self, example: Example) -> Example:
        if example.name not in self.features:
            self.features[example.name] = self.encode(self.frames(example))
        return replace(example, features=self.features[example.name])

    def frames(self, example: Example) -> Tensor:
        found: Tensor = self.source.decode(example.row)
        return found


def run(
    inputs: Path,
    versions: Path,
    videos: Path,
    checkpoints: Path,
    cache: Path,
    events: Path,
    feet: Path,
    output: Path,
    device: torch.device,
) -> Row:
    """``inputs`` has the views and their teacher, ``versions`` the manifest of the frames,
    and ``cache`` the encoder and its code."""
    start, cfg = time.monotonic(), load()
    data = Views(inputs, frames=versions / FRAMES)
    source = Videos(data, videos, device)
    parts = job.parts_from(checkpoints, cache, source.film, device)
    tables = open_tables(
        cfg, events, feet, data.source.manifest_sha, checkpoints, parts.fk
    )
    rows = {example_key(row): row for row in data.source.rows}
    tables.require([rows[name] for name in VIEWS])
    views = []
    for name in VIEWS:
        v = data.view(rows[name])
        views.append(
            Example(v.row, v.table, v.labels, torch.empty(0), player_slots=v.slots)
        )
    stats = statistics(training_views(inputs))
    output.mkdir(parents=True)

    def save(row: Row) -> None:
        line = json.dumps(row, allow_nan=False)
        with (output / "rows.jsonl").open("a") as f:
            print(line, file=f)
        print(line, flush=True)

    supply = Encoded(parts, source)
    trial = Trial(cfg, parts.fk, stats, tables, supply, device, save)
    for size, draws in (("one draw", 1), ("four draws", cfg.draws)):
        for case in CASES:
            plan = plan_of(cfg, case, draws)
            about = dict(item="case", case=case, size=size, repeat=0)
            row = trial.update(views[0], plan, "split", **about)
            if draws == 1 and "too_large" in row:
                raise MemoryError(f"{case}: one draw is too large for this GPU")
    if not weights_finite(trial.network):
        raise FloatingPointError("The updates have left weights that are not finite")
    stats = stats.to(device)
    found = dict(
        commit=job.commit(),
        config=cfg.record(),
        feet_sha256=tables.feet.sha256,
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        cases=by_case(trial.rows),
        sampler=list(time_sampler(trial, parts.fk, views[1:], stats)),
        seconds=time.monotonic() - start,
    )
    save_json_atomic(found, output / "summary.json")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    names = "inputs", "versions", "videos", "checkpoints", "cache", "events", "feet"
    for name in (*names, "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    from ..scripts.flow import gpu_device

    with sdpa_kernel(job.BACKENDS):
        found = run(**vars(args), device=gpu_device())
    shown = ("cases", "sampler", "seconds")
    print(json.dumps({k: found[k] for k in shown}, indent=1), flush=True)


if __name__ == "__main__":
    main()
