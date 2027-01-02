"""Three short trainings side by side: does one with decoded features go another way?

``Q0`` trains on the stored features, as E035 did. ``Q0-seed`` differs from it in all that
is drawn within an update: times, noise, kinds, left out layers and dropout. The scheme
differs from it in nothing but the features, which it decodes on the GPU for each of its
updates. The order of the views, the first weights and the state of the optimizers are the
same in all three. One read of a view serves them, see ``selfcorrect.run.updates``.

There are two segments, see ``SEGMENTS`` and the details in E037. ``basic`` starts at the
first weights and never draws. Its views are the first ones of the run of E035. They stay
in RAM and come again in the order of that run. ``visual`` goes on from E035 after 40,000
updates, with its next views and its next draws. So ``Q0`` is E035 there, and every one of
its updates stands beside the log of that run. The first update of a segment has to agree
with the log, or the job stops.

Before all that, the job makes two updates of ``visual`` and throws them away: its first
one, which has to agree with the log, and its longest one with a drawing, which takes the
most memory. What does not fit together then ends the job within minutes.

A segment is trained, its weights are saved and then scored, before the next one begins.
What only informs is scored last, so that a job that ends early may still decide.
The scores are those of a short average of the weights, ``EMA``. Nothing is chosen here:
``short_tables`` compares the results.

python -m src.tasks.mono_scene_fm.compression.short TRAINING NAME [--mb-per-s 150]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import chain, islice
from pathlib import Path
from typing import Any, NamedTuple

import torch
from safetensors.torch import save_file
from torch import Tensor
from torch.nn.attention import sdpa_kernel

from src.tennis_scene.analytics.ingest.input_files import FileRef
from src.utils.io import save_json, save_json_atomic

from ..allmatch.data import load_views
from ..allmatch.job import tell_stuck
from ..allmatch.placement import Loading
from ..evaluation.body import Body
from ..features.inputs import Row
from ..features.store import example_key
from ..models.state import Statistics
from ..scripts.flow import gpu_device, run_directory
from ..selfcorrect import job
from ..selfcorrect.cause_tables import VAL
from ..selfcorrect.config import NAME, Config
from ..selfcorrect.curves import in_turns
from ..selfcorrect.data import Grids
from ..selfcorrect.network import SceneNetwork
from ..selfcorrect.order import Step, steps
from ..selfcorrect.run import (
    Learner,
    Parts,
    dropout_state,
    monitor,
    read,
    saved_statistics,
    updates,
)
from ..selfcorrect.schedule import Draw, draws, of_update
from ..selfcorrect.scope import BUFFERS
from ..selfcorrect.score import GEOMETRY_ONLY, REGISTERED, Sampler, generate_some
from ..selfcorrect.supply import Film
from ..selfcorrect.updater import BaseUpdater
from ..training.data import Dataset, Example
from ..training.disk import MB_PER_S, SharedDisk, Staging, digest, each
from ..training.ending import guard
from ..training.pinned import share
from ..training.saving import LOG
from ..training.usage import watch
from .fixed import BASE, Plan
from .restored import restored

# What E035 has left: its weights and everything beside them, and the log of its updates.
UPDATES = 40_000
WEIGHTS_SHA256 = "b8c8d63eb46e1c0eeb07bd8fef08f18adbef94807640ee50f47900c8e370efcc"
LOG_SHA256 = "9ba63e25fd28a9fdfc0d9e00579128be2405b720103381a43c6eabac038a3894"
ANOTHER_SEED = 43
EMA = 0.99
# Of the loss of the first update, relative to that in the log.
NEAR = 1e-4
SAME = "name", "flipped", "frames", "learning_rate", "draws"
LOOK_EVERY = 10  # updates between two looks at how far the weights are apart
SHOW_EVERY = 50
SEED, START = f"{BASE}-seed", f"{BASE}-start"
METRICS, LOSSES, VIEWS = "metrics.jsonl", "val.jsonl", "views.jsonl"
REHEARSAL = "rehearsal.jsonl"
SAVED = "weights"  # beside the outputs


class Segment(NamedTuple):
    name: str
    start: int  # updates of E035 before it
    updates: int
    examples: int | None  # the first ones of E035, and no others. They stay in RAM
    samplers: tuple[Sampler, ...]  # for the scores at its end
    val_every: int

    @property
    def visual(self) -> bool:
        return any(s.visual for s in self.samplers)


SEGMENTS = (
    Segment("basic", 0, 2000, 240, (GEOMETRY_ONLY,), 500),
    Segment("visual", UPDATES, 500, None, (GEOMETRY_ONLY, REGISTERED), 250),
)


def undrawn(found: Iterable[Draw]) -> list[Draw]:
    """With the projected points alone, as at every validation of E035."""
    return [d._replace(kind="projected") if d.kind == "redrawn" else d for d in found]


def planned(cfg: Config, views: int, segment: Segment) -> list[Step]:
    """The updates of a segment. The draws of ``ANOTHER_SEED`` come after those of E035,
    so the frames are read if any of the three trainings needs them."""
    found = steps(cfg, views, segment.start)
    if segment.examples is not None:
        first = list(islice(found, segment.examples))
        held = {(s.view, s.mirrored) for s in first}
        found = chain(first, (s for s in found if (s.view, s.mirrored) in held))
    other = cfg.model_copy(update=dict(seed=ANOTHER_SEED))
    result = []
    for done, step in enumerate(islice(found, segment.updates), segment.start):
        both = [*of_update(cfg, done), *draws(other, f"update:{done}")]
        if not segment.visual:
            both = undrawn(both)
        result.append(step._replace(done=done, draws=both))
    return result


class Trainee(Learner):
    """One of the three. ``label`` says which one, also if it breaks down."""

    def __init__(
        self,
        label: str,
        scheme: str,
        cfg: Config,
        data: Dataset,
        device: torch.device,
        parts: Parts,
        saved: Row | None,
    ):
        super().__init__(cfg, data, device, parts)
        self.label, self.scheme, self.other = label, scheme, label == SEED
        if saved is not None:
            # An optimizer may keep the very tensors that it gets.
            self.go_on(saved | dict(optimizer=deepcopy(saved["optimizer"])))
        if self.other:
            self.updater.rng.manual_seed(ANOTHER_SEED)
            torch.manual_seed(ANOTHER_SEED)
            self.dropout = dropout_state(device)

    @contextmanager
    def turn(self) -> Iterator[BaseUpdater[Any]]:
        try:
            with super().turn() as updater:
                yield updater
        except Exception as exc:
            exc.add_note(f"In the training of {self.label}")
            raise

    def reads(self, example: Example) -> Example:
        grid = example.features
        assert isinstance(grid, Tensor)
        return replace(example, features=restored(self.scheme, grid.to(self.device)))

    def plan(self, step: Step) -> list[Draw]:
        count = self.cfg.draws
        mine: list[Draw] = step.draws[count:] if self.other else step.draws[:count]
        return mine

    def weights(self) -> dict[str, Tensor]:
        return {k: v.detach() for k, v in self.updater.averages.live.items()}


def on_stored(scheme: str) -> str:
    """The label of what has trained with the scheme and reads the stored features."""
    return f"{scheme}-on-{BASE}"


def copied(weights: Mapping[str, Tensor]) -> dict[str, Tensor]:
    return {k: v.clone() for k, v in weights.items()}


def between(a: Mapping[str, Tensor], b: Mapping[str, Tensor]) -> float:
    return float(torch.stack([(a[k] - b[k]).square().sum() for k in a]).sum().sqrt())


def beside_the_log(row: Row, old: Row) -> Row:
    """An update of E035, made again."""
    loss, its = (r["train"]["total"] for r in (row, old))
    return dict(
        other=[key for key in SAME if row[key] != old[key]],
        loss=its,
        relative=abs(loss - its) / abs(its),
        same_bits=row["train"] == old["train"]
        and row["grad_norm_before_clip"] == old["grad_norm_before_clip"],
    )


def require_the_log(found: Row) -> None:
    if found["other"] or not found["relative"] <= NEAR:
        raise ValueError(f"The first update is not that of E035: {found}")


def distances(learners: Sequence[Trainee], first: Mapping[str, Tensor]) -> list[Row]:
    """How far the first training has come, and the others from it, as parts of that."""
    usual, *others = (x.weights() for x in learners)
    moved = between(usual, first)
    return [
        dict(weights_moved=moved),
        *(dict(weights_apart=between(x, usual) / moved) for x in others),
    ]


def append(path: Path, row: Row) -> None:
    with path.open("a") as file:
        print(json.dumps(row, allow_nan=False), file=file)


def in_ram(
    examples: Sequence[Example], device: torch.device, resources: ExitStack
) -> list[Example]:
    """With their grids in RAM until ``resources`` are closed, each read once."""
    grids = [e.disk for e in examples]
    loading = Loading(sum(g.nbytes for g in grids if g is not None))
    held: list[Tensor] = []

    def fill(parts: list[Tensor]) -> None:
        each(loading, grids, parts)
        held.extend(parts)

    sizes = [g.elements for g in grids if g is not None]
    resources.enter_context(share(sizes, fill, device))
    return [
        replace(e, features=part.view(e.features.shape), disk=None)
        for e, part in zip(examples, held, strict=True)
        if isinstance(e.features, Tensor)
    ]


def decoded(
    scheme: str, examples: Sequence[Example], device: torch.device
) -> list[Example]:
    found = []
    for e in examples:
        assert isinstance(e.features, Tensor)
        grid = restored(scheme, e.features.to(device))
        found.append(replace(e, features=grid.cpu()))
    return found


@dataclass
class Trial:
    """What the segments share. ``val`` is in the order of E035, and in RAM before the
    first of them."""

    scheme: str
    cfg: Config
    data: Dataset
    film: Film
    parts: Parts
    body: Body
    saved: Row
    stats: Statistics
    log: Path
    disk: SharedDisk
    device: torch.device
    output: Path

    def logged(self, start: int, count: int) -> list[Row]:
        """What E035 has left of ``count`` updates after ``start`` ones."""
        with self.log.open() as lines:
            return [json.loads(line) for line in islice(lines, start, start + count)]

    def dataset(
        self, segment: Segment, order: Sequence[Step], resources: ExitStack
    ) -> Dataset:
        train = list(self.data.train)
        half = len(train) // 2
        used = sorted({s.view + half * s.mirrored for s in order})
        elements = 1  # nothing may be read into it
        if segment.examples is None:
            grids = [e.disk for e in (train[i] for i in used)]
            elements = max(g.elements for g in grids if g is not None)
        else:
            held = in_ram([train[i] for i in used], self.device, resources)
            for i, example in zip(used, held, strict=True):
                train[i] = example
        pin = self.device.type == "cuda"
        staging = Staging(elements, self.disk, pin=pin, buffers=BUFFERS)
        return replace(self.data, train=train, staging=staging)

    def trainees(self, segment: Segment, data: Dataset) -> list[Trainee]:
        saved = self.saved if segment.start else None
        return [
            Trainee(label, scheme, self.cfg, data, self.device, self.parts, saved)
            for label, scheme in (
                (BASE, BASE),
                (SEED, BASE),
                (self.scheme, self.scheme),
            )
        ]

    def rehearse(self, segment: Segment) -> None:
        """Its first update, and its longest one that draws in ``BASE`` and the scheme.

        Each training makes both. Only the first one is an update of E035: the other has
        not had those between them. Nothing of it stays but its rows."""
        order = planned(self.cfg, len(self.data.train) // 2, segment)
        drawing = [
            s
            for s in order[1:]
            if any(d.kind == "redrawn" for d in s.draws[: self.cfg.draws])
        ]
        longest = max(drawing, key=lambda s: self.data.train[s.view].frames)
        both = [order[0], longest._replace(done=segment.start + 1)]
        (old,) = self.logged(segment.start, 1)
        with ExitStack() as resources:
            # With the buffers of the whole segment, as they will be.
            data = self.dataset(segment, order, resources)
            learners = self.trainees(segment, data)
            for rows in updates(learners, data, lambda: both, self.film):
                first = rows[0]["step"] == segment.start + 1
                if first:
                    rows[0]["of_the_log"] = beside_the_log(rows[0], old)
                for learner, row in zip(learners, rows, strict=True):
                    append(self.output / REHEARSAL, dict(label=learner.label) | row)
                if first:
                    require_the_log(rows[0]["of_the_log"])

    def train(self, segment: Segment, place: Path) -> dict[str, dict[str, Tensor]]:
        """The averages of the weights of each training, and where ``visual`` began."""
        order = planned(self.cfg, len(self.data.train) // 2, segment)
        # Without the drawings of E035, only its first update has been the same.
        old = self.logged(segment.start, segment.updates if segment.visual else 1)
        with ExitStack() as resources:
            begin = time.monotonic()
            data = self.dataset(segment, order, resources)
            learners = self.trainees(segment, data)
            labels = [x.label for x in learners]
            for label in labels:
                (place / label).mkdir(parents=True)
            first = copied(learners[0].weights())
            start = time.monotonic()
            print(f"{segment.name}: ready in {start - begin:.0f} s", flush=True)

            def look(step: int, **more: object) -> None:
                found = monitor(learners, data.val)
                row = dict(zip(labels, found, strict=True))
                append(place / LOSSES, dict(step=step, losses=row, **more))

            if segment.start:
                (before,) = self.logged(segment.start - 1, 1)
                look(segment.start, of_the_log=before["val"])
            for rows in updates(learners, data, lambda: order, self.film):
                self.disk.progress.beat()  # ``basic`` reads nothing for a long time
                step = rows[0]["step"]
                count = step - segment.start
                if count == 1 or count % LOOK_EVERY == 0:
                    found = distances(learners, first)
                    rows = [row | its for row, its in zip(rows, found, strict=True)]
                if count <= len(old):
                    rows[0]["of_the_log"] = beside_the_log(rows[0], old[count - 1])
                for label, row in zip(labels, rows, strict=True):
                    append(place / label / METRICS, row)
                if count == 1:
                    require_the_log(rows[0]["of_the_log"])
                if count % segment.val_every == 0 or count == segment.updates:
                    look(step)
                if count % SHOW_EVERY == 0:
                    seconds = (time.monotonic() - start) / count
                    print(f"{segment.name} {step}: {seconds:.3f} s", flush=True)
            averages = {
                x.label: copied(x.updater.averages.copies[str(EMA)]) for x in learners
            }
        if segment.start:
            averages[START] = first
        return averages

    def score(
        self,
        segment: Segment,
        averages: Mapping[str, Mapping[str, Tensor]],
        place: Path,
    ) -> Iterator[None]:
        """Stops once all that decides is there. What follows is a reference: the one that
        has trained with the scheme reads the stored features."""
        val = {e.name: e for e in self.data.val}
        rows = in_turns([e.row for e in self.data.val])
        usual = [val[example_key(row)] for row in rows]
        other = decoded(self.scheme, usual, self.device)

        def generate(
            label: str, trained: str, views: list[Example], s: Sampler
        ) -> None:
            network = SceneNetwork(self.cfg)
            network.load_state_dict(averages[trained], strict=True)
            network.to(self.device).requires_grad_(False)
            generate_some(
                network,
                self.stats,
                [(VAL, e) for e in views],
                self.parts,
                self.body,
                place / label,
                s,
                with_steps=False,
            )

        for sampler in segment.samplers:
            generate(BASE, BASE, usual, sampler)
            generate(SEED, SEED, usual, sampler)
            generate(self.scheme, self.scheme, other, sampler)
            if START in averages and not sampler.visual:
                generate(START, START, usual, sampler)
        yield
        for sampler in segment.samplers:
            generate(on_stored(self.scheme), self.scheme, usual, sampler)


def run(
    output: Path, training: str, scheme: str, limit: float, resources: ExitStack
) -> None:
    start, device = time.monotonic(), gpu_device()
    scope = job.scope_of(NAME)
    disk = SharedDisk(limit)
    resources.enter_context(guard(disk.progress, tell_stuck(disk)))
    resources.enter_context(sdpa_kernel(job.BACKENDS))
    usage = resources.enter_context(watch(device))
    log = run_directory().parent / training / "result-files" / LOG
    log = FileRef(log, LOG_SHA256).verify()
    data = scope.views(job.versions())
    data.require_all()
    grids = Grids(data, scope.cfg)
    identity = data.identity(grids)
    checkpoint = job.kept_at(training, UPDATES)
    if (found := digest(checkpoint, disk)) != WEIGHTS_SHA256:
        raise ValueError(f"{checkpoint}: {found}, not {WEIGHTS_SHA256}")
    saved = read(checkpoint, scope.cfg, identity, device)
    # The averages of E035 reach back too far for so few updates. This one begins anew.
    cfg = scope.cfg.model_copy(update=dict(ema_decays=(EMA,), scored_ema=EMA))
    saved["averages"] = {str(EMA): saved["model"]}
    stats = saved_statistics(saved)
    rows, watched = data.training_rows()
    views = load_views(data, grids, [*rows, *watched], disk).open().val
    body, body_sha256 = Body.load(job.shared() / "ckpt", device)
    info = job.about("short", scope.cfg, identity, training, NAME) | dict(
        scheme=scheme,
        source_sha256=WEIGHTS_SHA256,
        log_sha256=LOG_SHA256,
        training_commit=saved["commit"],
        body_sha256=body_sha256,
        ema=EMA,
        another_seed=ANOTHER_SEED,
        mb_per_s=limit,
        planned=[
            s._asdict() | dict(samplers=[x.name for x in s.samplers]) for s in SEGMENTS
        ],
        segments={},
    )
    save_json(info, output / job.SUMMARY)
    parts = job.open_parts(identity, device, disk, cfg.visual)
    train = views[: len(rows)]
    trial = Trial(
        scheme=scheme,
        cfg=cfg,
        data=Dataset(train, views[len(rows) :], identity, stats=stats),
        film=parts.film([e.row for e in train[: len(train) // 2]]),
        parts=parts,
        body=body,
        saved=saved,
        stats=stats.to(device),
        log=log,
        disk=disk,
        device=device,
        output=output,
    )
    begin = time.monotonic()
    trial.rehearse(SEGMENTS[-1])
    info["rehearsal"] = dict(seconds=time.monotonic() - begin, memory=dict(usage))
    save_json_atomic(info, output / job.SUMMARY)
    print(f"rehearsal: {info['rehearsal']}", flush=True)
    trial.data = replace(trial.data, val=in_ram(trial.data.val, device, resources))
    for segment in SEGMENTS:
        begin = time.monotonic()
        place = output / segment.name
        averages = trial.train(segment, place)
        trained = time.monotonic()
        kept = run_directory() / SAVED / segment.name
        kept.mkdir(parents=True)
        for label, weights in averages.items():
            save_file(
                {k: v.contiguous().cpu() for k, v in weights.items()},
                kept / f"{label}.safetensors",
            )
        info["segments"][segment.name] = seconds = dict(train=trained - begin)
        for _ in trial.score(segment, averages, place):
            seconds["score"] = time.monotonic() - trained
            save_json_atomic(info, output / job.SUMMARY)
        seconds["all"] = time.monotonic() - begin
        save_json_atomic(info, output / job.SUMMARY)
    info |= dict(
        seconds=time.monotonic() - start, memory=dict(usage), disk=disk.totals()
    )
    save_json_atomic(info, output / job.SUMMARY)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", metavar="RUN_ID")
    parser.add_argument("scheme", metavar="NAME")
    parser.add_argument(
        "--mb-per-s", type=float, default=MB_PER_S, help="of all reads of the job"
    )
    args = parser.parse_args()
    if not 0 < args.mb_per_s <= MB_PER_S:
        parser.error(f"At most {MB_PER_S:g} MB/s for everything that reads")
    if Plan([args.scheme]).lossless:
        parser.error(f"{args.scheme} loses nothing, so its training is that of {BASE}")
    output = Path(os.environ["TENNIS_MEIJI_IA_OUTPUT_DIR"])
    with ExitStack() as resources:
        run(output, args.training, args.scheme, args.mb_per_s, resources)


if __name__ == "__main__":
    main()
