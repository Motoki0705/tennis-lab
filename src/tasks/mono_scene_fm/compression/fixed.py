"""The finished network of E035, with what a scheme gives back in place of its features.

One job on the server reads every validation view of match_001 once, and generates it from
the same first noise with the features of each scheme in turn. They are what the network
reads of the video, and also the ``F`` in the difference ``F' - F`` of every drawing. Each
scheme has the registered generation, and the one without drawings beside it. ``Q0`` are
the stored features. They come twice, which shows what the GPU changes by itself.

A scheme without a loss only has to give back the same bits. The others also decode the
beginning of the first view on the CPU, see ``devices``.

``Q0`` has to make again what two earlier jobs have left: the predictions of the one, and
the estimates of every step of the other. The bits are compared, and the job stops if the
scenes are further apart than ``steps.ACROSS``.

The views come in turns: one of every clip, and then the next camera. So those that are
complete are a fair part at any time. The first of every clip are probed, see ``probes``,
and the change of the drawings is measured in all of them. The estimates stay in the
directory of the run. ``fixed_tables`` compares the rest. Nothing is chosen here.

With ``--held-out`` the views are those of match_006, for a report on the one scheme that
was chosen before. Only this scheme is generated. Beside it stand the errors that the
earlier job has left, so ``Q0`` is made again for the first view alone, and has to give the
same bits there. The probes then look at the generation of the scheme.

python -m src.tasks.mono_scene_fm.compression.fixed TRAINING NAME... \
    --predictions RUN_ID --estimates RUN_ID [--steps FILE] [--held-out]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from collections.abc import Sequence
from contextlib import ExitStack, closing
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors.torch import load_file
from torch import Tensor
from torch.nn.attention import sdpa_kernel

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.io import save_json, save_json_atomic

from ..allmatch.data import load_views
from ..allmatch.job import tell_stuck
from ..evaluation.body import Body, Motion
from ..evaluation.postprocess import load_prediction
from ..features.inputs import Row
from ..features.store import example_key
from ..models.state import Statistics
from ..scripts.flow import fetch_from, gpu_device, run_directory
from ..selfcorrect import estimates, job
from ..selfcorrect.cause_tables import HELD_OUT, VAL
from ..selfcorrect.config import NAME
from ..selfcorrect.contacts import EventTable
from ..selfcorrect.curves import in_turns
from ..selfcorrect.data import Grids
from ..selfcorrect.network import SceneNetwork
from ..selfcorrect.objective import Clip, clip_of
from ..selfcorrect.run import Parts, finished
from ..selfcorrect.schedule import drawing_steps
from ..selfcorrect.score import (
    GEOMETRY_ONLY,
    REGISTERED,
    Sampler,
    films_of,
    run_sampler,
    saved,
)
from ..selfcorrect.steps import ACROSS, between, require_same, same_bits
from ..selfcorrect.study import Study
from ..training.data import Example
from ..training.disk import SharedDisk
from ..training.ending import guard
from .devices import on_both, require_near
from .lossless import orders
from .probes import Seen, of_attention, of_change, watched
from .regions import regions
from .restored import restored

BASE, AGAIN = "Q0", "Q0-again"
WITH_CONTACTS = "e036-d"  # the condition that names the table of the contacts
SAMPLERS = (REGISTERED, GEOMETRY_ONLY)
DRAWING = drawing_steps(REGISTERED.steps, REGISTERED.drawings)
# MB/s, of the 150 for the whole job. The estimates are read and written beside them.
READS = 120.0
COMPARED = 64  # grids of the first view, on the GPU and the CPU
MOST = 2  # schemes beside Q0, for which the time of the job is meant
STEPS_SHA256 = "47afc7ddfd402b49568e5967a4d9f6f625764bb77f550df6a96eb08d5c6b3375"
PROBES, VIEWS, DEVICES = "probes.json", "views.json", "devices.json"


def equal(a: Tensor, b: Tensor) -> bool:
    return bool(torch.equal(a.view(torch.int16), b.view(torch.int16)))


class Plan:
    """What the names ask for. A wrong one stops here, before anything is read."""

    def __init__(
        self, names: Sequence[str], steps: Tensor | None = None, part: str = VAL
    ):
        if len(set(names)) != len(names) or BASE in names:
            raise ValueError(f"Every scheme once, and {BASE} comes by itself: {names}")
        self.steps = steps
        for name in names:
            restored(name, torch.ones(1, 4, 8, 768, dtype=torch.bfloat16), steps)
        self.lossless = [name for name in names if name in orders()]
        self.others = [name for name in names if name not in orders()]
        if len(self.others) > MOST:
            raise ValueError(f"At most {MOST} schemes with a loss: {self.others}")
        self.part = part
        if part == HELD_OUT and not len(self.others) == len(names) == 1:
            raise ValueError(f"{part} is for the one scheme that was chosen: {names}")

    @property
    def generated(self) -> dict[str, str]:
        """The scheme of every label, in the order to run them."""
        again = {} if self.part == HELD_OUT else {AGAIN: BASE}
        return {BASE: BASE} | again | {name: name for name in self.others}

    @property
    def watched(self) -> str:
        """The generation that the probes look at, which every view has."""
        return self.others[0] if self.part == HELD_OUT else BASE

    def runs(self, label: str, first: bool) -> bool:
        """In the first view, or in another one."""
        return first or self.part != HELD_OUT or label != BASE


def steps_from(path: Path) -> Tensor:
    """Those of Qc, the same as in the small comparison."""
    return load_file(FileRef(path, STEPS_SHA256).verify())["steps"]


class Earlier:
    """What two jobs have left of the same generations."""

    def __init__(self, runs: Path, predictions: str, its_estimates: str, part: str):
        self.predictions = runs / predictions / "result-files"
        self.estimates = runs / its_estimates / job.ESTIMATES
        self.part = part

    def prediction(self, name: str) -> Path:
        place: Path = self.predictions / REGISTERED.name / self.part / "predictions"
        return place / f"{name}.npz"

    def seen(self, sampler: Sampler, name: str) -> Path:
        place: Path = self.estimates / sampler.name / self.part
        return place / f"{name}.npz"

    def require(self, names: Sequence[str]) -> None:
        for name in names:
            for path in (
                self.prediction(name),
                *(self.seen(s, name) for s in SAMPLERS),
            ):
                if not path.is_file():
                    raise FileNotFoundError(path)


def apart(name: str, mine: Path, other: Path, body: Body) -> Row:
    """Two files of estimates: the bits of all of them, and how far the scenes are."""
    a, b = estimates.load(mine), estimates.load(other)
    if a.slots != b.slots or len(a.scenes) != len(b.scenes):
        raise ValueError(f"{other}: other players or steps")
    own, others = (body.skeleton(x.scenes[-1]) for x in (a, b))
    return dict(
        view=name,
        same_bits=all(same_bits(x, y) for x, y in zip(a.scenes, b.scenes, strict=True)),
        **between(own, others, np.flatnonzero(a.slots).tolist()),
    )


@dataclass
class Bench:
    """Runs the views one after the other. What one gives is written before the next."""

    plan: Plan
    network: SceneNetwork
    stats: Statistics
    parts: Parts
    body: Body
    contacts: EventTable
    earlier: Earlier
    output: Path
    seen: Path
    rows: dict[Path, list[Row]] = field(default_factory=lambda: defaultdict(list))
    probes: list[Row] = field(default_factory=list)

    def generated(
        self,
        label: str,
        sampler: Sampler,
        clip: Clip,
        e: Example,
        truth: Motion,
        frames: Tensor,
    ) -> Seen:
        """The scenes, their errors and the estimates of one generation."""
        place = self.output / label / sampler.name / self.plan.part
        (place / "predictions").mkdir(parents=True, exist_ok=True)
        kept = self.file(label, sampler, e.name).parent
        with watched(self.network, self.parts) as (parts, seen):
            found, made = run_sampler(
                sampler, self.network, clip, e.frames, frames, parts
            )
        row = saved(e, truth, found, made, self.stats, self.body, place, True, kept)
        self.rows[place].append(row)
        save_json_atomic(self.rows[place], place / VIEWS)
        print(label, sampler.name, e.name, f"{row['seconds']:.2f} s", flush=True)
        return seen

    def file(self, label: str, sampler: Sampler, name: str) -> Path:
        place: Path = self.seen / label / sampler.name / self.plan.part
        return place / f"{name}.npz"

    def beside_earlier(self, sampler: Sampler, name: str, frames: int) -> Row:
        mine = self.file(BASE, sampler, name)
        row = apart(name, mine, self.earlier.seen(sampler, name), self.body)
        if sampler == REGISTERED:
            other = load_prediction(self.earlier.prediction(name), frames)
            row["same_prediction"] = same_bits(estimates.load(mine).scenes[-1], other)
        require_same([row], "The stored features", ACROSS)
        if self.plan.part == HELD_OUT and not (
            row["same_bits"] and row.get("same_prediction", True)
        ):
            raise ValueError(f"The earlier errors are not those of this job: {row}")
        return row

    def on_the_cpu(self, grid: Tensor, device: torch.device) -> None:
        found = {
            name: on_both(name, grid, device, self.plan.steps)
            for name in self.plan.others
        }
        save_json(found, self.output / DEVICES)
        print(json.dumps(found), flush=True)
        for name, row in found.items():
            require_near(name, row)

    def view(self, e: Example, frames: Tensor, probed: bool) -> None:
        loaded, device = e.loaded(), self.body.device
        grid = loaded.features
        assert isinstance(grid, Tensor)
        first = not self.probes
        if first:
            self.on_the_cpu(grid[:COMPARED], device)
        clip, stored = clip_of(loaded, self.stats, device), grid.to(device)
        for name in self.plan.lossless:
            if not equal(restored(name, stored), stored):
                raise ValueError(f"{name}, {e.name}: not the same bits")
        truth = self.body(e.target())
        clips, earlier, again = {}, {}, {}
        for label, name in self.plan.generated.items():
            found = restored(name, stored, self.plan.steps).to(clip.features.dtype)
            clips[label] = clip._replace(features=found)
            for sampler in SAMPLERS if self.plan.runs(label, first) else ():
                seen = self.generated(label, sampler, clips[label], e, truth, frames)
                if label == BASE:
                    # Another model or input should not go on for long.
                    its = self.beside_earlier(sampler, e.name, e.frames)
                    earlier[sampler.name] = its
                if label == self.plan.watched and sampler == REGISTERED:
                    usual = seen
                if label == AGAIN:
                    mine, other = (self.file(x, sampler, e.name) for x in (AGAIN, BASE))
                    again[sampler.name] = apart(e.name, mine, other, self.body)
        where = regions(e, truth, self.contacts.of(e))
        features = {k: v.features for k, v in clips.items() if k != AGAIN}
        row: Row = dict(view=e.name, clip=e.row["clip"], earlier=earlier, again=again)
        row["change"] = {
            name: {
                str(step): of_change(features[name], features[BASE], new, where)
                for step, new in zip(DRAWING, usual.drawings, strict=True)
            }
            for name in self.plan.others
        }
        if probed:
            row["attention"] = of_attention(
                self.network, usual, features, BASE, DRAWING, clip.slots
            )
        self.probes.append(row)
        save_json_atomic(self.probes, self.output / PROBES)


def run(
    output: Path,
    training: str,
    plan: Plan,
    predictions: str,
    its_estimates: str,
    resources: ExitStack,
) -> None:
    start, device = time.monotonic(), gpu_device()
    scope = job.scope_of(NAME)
    cfg = scope.cfg
    disk = SharedDisk(READS)
    resources.enter_context(guard(disk.progress, tell_stuck(disk)))
    resources.enter_context(sdpa_kernel(job.BACKENDS))
    data = scope.views(job.versions())
    data.require_all()
    rows = in_turns(
        sorted(data.scored_rows()[plan.part], key=lambda r: (r["clip"], r["camera"]))
    )
    earlier = Earlier(run_directory().parent, predictions, its_estimates, plan.part)
    names = [example_key(r) for r in rows]
    earlier.require([x for i, x in enumerate(names) if plan.runs(BASE, i == 0)])
    grids = Grids(data, cfg)
    examples = load_views(data, grids, rows, disk).open().val
    identity = data.identity(grids)
    learned = job.scope_of(WITH_CONTACTS).cfg
    contacts = Study(WITH_CONTACTS).targets(learned, identity, job.versions())
    assert contacts is not None
    contacts.require(rows)
    temp = resources.enter_context(TemporaryDirectory(dir=run_directory()))
    checkpoint = fetch_from(
        Path(temp),
        training,
        Study(NAME).outputs(),
        Study(NAME).places()[NAME],
        disk.progress,
    )
    network, stats, its = finished(checkpoint, cfg, identity, device, cfg.scored_ema)
    body, body_sha256 = Body.load(job.shared() / "ckpt", device)
    info = job.about("fixed", cfg, identity, training, NAME) | dict(
        part=plan.part,
        source_sha256=file_sha256(checkpoint),
        training_commit=its["commit"],
        generation_weights=f"ema {cfg.scored_ema}",
        body_sha256=body_sha256,
        generated=plan.generated,
        watched=plan.watched,
        lossless=plan.lossless,
        samplers=[s.name for s in SAMPLERS],
        predictions=predictions,
        estimates=its_estimates,
        event_table_sha256=contacts.sha256,
        views=[e.name for e in examples],
        probed=len({r["clip"] for r in rows}),
    )
    save_json(info, output / job.SUMMARY)
    parts = job.open_parts(identity, device, disk, cfg.visual)
    kept = run_directory() / job.ESTIMATES
    bench = Bench(plan, network, stats, parts, body, contacts, earlier, output, kept)
    with closing(films_of(examples, parts, True)) as films:
        for i, (e, frames) in enumerate(zip(examples, films, strict=True)):
            assert frames is not None
            bench.view(e, frames, probed=i < info["probed"])
    info["seconds"] = time.monotonic() - start
    save_json(info, output / job.SUMMARY)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", metavar="RUN_ID")
    parser.add_argument("schemes", nargs="+", metavar="NAME")
    for name in ("predictions", "estimates"):
        parser.add_argument(f"--{name}", required=True, metavar="RUN_ID")
    parser.add_argument("--steps", type=Path, help="the file for Qc")
    parser.add_argument("--held-out", action="store_true", help=f"{HELD_OUT} instead")
    args = parser.parse_args()
    plan = Plan(
        args.schemes,
        None if args.steps is None else steps_from(args.steps),
        HELD_OUT if args.held_out else VAL,
    )
    output = Path(os.environ["TENNIS_MEIJI_IA_OUTPUT_DIR"])
    with ExitStack() as resources:
        run(output, args.training, plan, args.predictions, args.estimates, resources)


if __name__ == "__main__":
    main()
