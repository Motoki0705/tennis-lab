"""The jobs of E038 on the server.

    check     how long an update of every kind takes and how much memory, with the real
              drawing. Then the training with few views: what the code does there, whether
              a restart goes on alike, and all that a run writes. Its weights go away
    pilot     the first part of the run, and then ``gradients`` of its weights
    gradients RUN_ID
              how hard every loss pulls in that pilot, the weights of the losses that the
              rule makes of it, and whether the network knows its errors, see ``weights``
              and ``calibration``
    train     the run, with the check before it. It begins when its settings are decided

All train by ``selfcorrect.job``, see there. ``study`` has what differs for E038.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, closing
from functools import partial
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn.attention import sdpa_kernel

from src.utils.io import save_json_atomic

from ..allmatch.data import Features, load_views
from ..features.inputs import Row
from ..selfcorrect import job
from ..selfcorrect.data import Views
from ..selfcorrect.gradients import choose
from ..selfcorrect.order import Step
from ..selfcorrect.packed import open_grids
from ..selfcorrect.run import Parts
from ..selfcorrect.supply import OpenFilm
from ..selfcorrect.timing import labelled
from ..training.data import Example, statistics
from ..training.disk import SharedDisk
from ..training.ending import RECORD_SECONDS, end_failed, publish
from ..training.placement import spawn_and_join
from ..training.saving import LAST
from .calibration import Calibration
from .config import NAME, PILOT, TRIAL, Config
from .gradients import LOOKS, RUN, at_the_start, from_checkpoint, measure, table
from .study import Study, carry, kept_file
from .tables import Tables
from .timing import time_updates
from .weights import by_loss, settings, weights

# The directories among the outputs.
TIMING, GRADIENTS = "timing", "gradients"
# For the times and for the gradients. A stuck GPU never ends.
MINUTES, MINUTES_OF_GRADIENTS = 40.0, 240.0
VIEWS = 60  # of the measurement, of all matches alike


class Opened(NamedTuple):
    """What a process needs for a look at the training, beside it."""

    cfg: Config
    data: Views
    grids: Features
    identity: Row
    disk: SharedDisk
    parts: Parts
    tables: Tables


def opened(study: Study, device: torch.device) -> Opened:
    (scope,) = study.scopes()
    cfg, data, disk = scope.cfg, scope.views(job.versions()), SharedDisk()
    grids = open_grids(data, cfg)
    identity = data.identity(grids)
    parts = job.open_parts(identity, device, disk)
    files = study.targets(cfg, identity, job.versions())
    tables = study.taught(files, job.shared() / "ckpt", parts.fk)
    return Opened(cfg, data, grids, identity, disk, parts, tables)


def append(path: Path, row: Row) -> None:
    with path.open("a") as file:
        print(json.dumps(row, allow_nan=False), file=file)


def times(output: Path) -> None:
    """A process of its own, so that all of its memory is free for the training."""
    from ..scripts.flow import gpu_device

    device = gpu_device()
    its = opened(Study(NAME), device)
    views = labelled(its.data, its.data.original_rows()[0])
    place = output / TIMING
    place.mkdir()
    with sdpa_kernel(job.BACKENDS):
        found = time_updates(
            views,
            its.parts.fk,
            its.tables,
            device,
            its.cfg,
            statistics(views),
            redraw=its.parts.redraw,
            save=partial(append, place / "rows.jsonl"),
        )
    found["commit"] = job.commit()
    save_json_atomic(found, place / "timing.json")
    shown = "cases", "ways", "ways_from_the_same_weights", "periods", "run", "sampler"
    print(json.dumps({k: found[k] for k in shown}, indent=1), flush=True)


def check(output: Path) -> None:
    """Neither half needs the other, so both run, and the job fails if one does. The
    weights go before the supervisor of the job sends what is left here."""
    try:
        code = spawn_and_join(times, output, limit=MINUTES * 60)
        reason = f"the times: exit code {code}" if code else ""
    except TimeoutError as exc:
        reason = f"the times: {exc}"
    if (output / TIMING).exists():
        publish([output / TIMING])  # the training may end the job by itself
    with ExitStack() as resources:
        job.training(output, Study(TRIAL), None, Study(TRIAL), resources)
    for path in (output / LAST.parent).glob(f"*{LAST.suffix}"):
        path.unlink()
    if reason:
        end(output, reason)


def end(output: Path, reason: str) -> None:
    """Of a job whose training, if it has one, is at its end."""

    def records() -> None:
        report = save_json_atomic(
            dict(failed=True, reason=reason), output / "failed.json"
        )
        publish([report])

    end_failed(records, reason, RECORD_SECONDS)


def with_frames(
    views: Sequence[Example], film: OpenFilm
) -> Iterator[tuple[Example, Tensor]]:
    """Each view with the frames of its video."""
    order = (Step(0, i, False, []) for i in range(len(views)))
    with closing(film([e.row for e in views])(order)) as frames:
        for example, its in zip(views, frames, strict=True):
            yield example.loaded(), its


def gradients(output: Path, run: str) -> None:
    """Of the pilot ``run``, and of views of the training alone. Its last weights give the
    weights of the losses, and do so first. Those on the way only tell whether the ratios
    have settled."""
    from ..scripts.flow import gpu_device, run_directory

    start, device = time.monotonic(), gpu_device()
    its = opened(Study(PILOT), device)
    cfg, place = its.cfg, output / GRADIENTS
    steps = cfg.total // 4, cfg.total // 2, cfg.total
    files = {step: kept_file(run_directory().parent / run, step) for step in steps}
    if absent := [path.name for path in files.values() if not path.is_file()]:
        raise FileNotFoundError(f"{run} has not kept {', '.join(absent)}")
    every = its.data.original_rows()[0]
    rows = choose(every, VIEWS, max(row["frames"] for row in every))
    views = load_views(its.data, its.grids, rows, its.disk).open().val
    place.mkdir()
    measured: list[Row] = []
    report: Row = dict(
        commit=job.commit(),
        source_run=run,
        config=cfg.record(),
        dataset=its.identity,
        views=[dict(name=e.name, frames=e.frames) for e in views],
        looks={name: look._asdict() for name, look in LOOKS.items()},
        measured=measured,
    )
    found: dict[tuple[str, int], list[Row]] = {}
    with sdpa_kernel(job.BACKENDS):
        for step in (cfg.total, *steps[:-1]):
            network, stats, about = from_checkpoint(
                files[step], cfg, its.identity, device, step
            )
            for name, look in LOOKS.items():
                if look.last and step != cfg.total:
                    continue
                some = views[:: look.every]
                log = place / f"{name}-{step}.jsonl"
                known = Calibration(cfg.log_variance)
                found[name, step] = measure(
                    network,
                    its.parts.fk,
                    stats,
                    with_frames(some, its.parts.film)
                    if look.drawn
                    else ((e.loaded(), None) for e in some),
                    its.tables,
                    look,
                    its.parts.redraw,
                    partial(append, log),
                    known,
                )
                measured.append(
                    dict(
                        look=name,
                        **about,
                        draws=len(found[name, step]),
                        by_loss=by_loss(found[name, step]),
                        table=table(found[name, step]),
                        calibration=known.report(),
                    )
                )
                print(f"{name} {step}: {time.monotonic() - start:.0f} s", flush=True)
                if (name, step) == (RUN, cfg.total):
                    loaded = (e.loaded() for e in views)
                    fresh = at_the_start(
                        cfg, its.parts.fk, stats, loaded, its.tables, device
                    )
                    chosen = weights(found[name, step], fresh)
                    named = dict(weights=chosen, settings=settings(chosen))
                    report |= dict(at_the_start=fresh, **named)
                    print(json.dumps(named, indent=1), flush=True)
                save_json_atomic(report, place / "gradients.json")
    report["seconds"] = time.monotonic() - start
    save_json_atomic(report, place / "gradients.json")


def measured(output: Path, run: str) -> None:
    """Beside the training, so a failure here leaves its records and its weights."""
    try:
        code = spawn_and_join(gradients, output, run, limit=MINUTES_OF_GRADIENTS * 60)
        reason = f"the gradients: exit code {code}" if code else ""
    except TimeoutError as exc:
        reason = f"the gradients: {exc}"
    if reason:
        if (output / GRADIENTS).exists():
            publish([output / GRADIENTS])
        end(output, reason)


def trained(output: Path, study: Study, resume: str | None) -> None:
    from ..scripts.flow import run_directory

    here = run_directory()
    if resume is not None:
        carry(here.parent / resume, here)
    with ExitStack() as resources:
        job.training(output, study, resume, study, resources)


def pilot(output: Path, resume: str | None) -> None:
    """No other training takes its weights: their settings are others, see
    ``selfcorrect.run.read``."""
    from ..scripts.flow import run_directory

    trained(output, Study(PILOT), resume)
    measured(output, run_directory().name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("check")
    for name in ("pilot", "train"):
        stages.add_parser(name).add_argument("--resume", metavar="RUN_ID")
    stages.add_parser("gradients").add_argument("run", metavar="RUN_ID")
    args = parser.parse_args()
    output = Path(os.environ["TENNIS_MEIJI_IA_OUTPUT_DIR"])
    if args.stage == "check":
        check(output)
        return
    if args.stage == "pilot":
        pilot(output, args.resume)
        return
    if args.stage == "gradients":
        measured(output, args.run)
        return
    trained(output, Study(NAME), args.resume)


if __name__ == "__main__":
    main()
