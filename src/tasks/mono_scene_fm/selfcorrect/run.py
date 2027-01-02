"""The run: its updates in order, its checkpoints, and going on from one of them.

A restart writes to a fresh run. It takes up the weights, both optimizers, the averages
and the random numbers where the checkpoint left them, and the rest follows from the
configuration and the number of the update.

Conditions with the same updates may train side by side: each of them ends as it would
alone, and what they need is read once.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Generic

import torch
from torch import Tensor

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.artifact_store import ArtifactStore
from src.utils.io import save_json

from ..features.inputs import Row
from ..models.feedback import LimbFK
from ..models.state import Scene, Statistics
from ..training.data import Dataset, Example, statistics
from ..training.disk import reading
from ..training.ending import Outlook
from ..training.runner import numbers, same_statistics
from ..training.saving import LAST, LOG, Saver, send
from .config import Common, Config, Settings, leading
from .network import SceneNetwork, Tokens
from .objective import described, losses
from .order import Step, steps
from .schedule import Draw, draws, under
from .supply import Film, OpenFilm, Order, supply
from .updater import BaseUpdater, Network, Updater

WAITS = ("prefetch_wait_seconds", "film_wait_seconds")


@dataclass(frozen=True)
class Parts:
    """The frozen things of a process that no checkpoint holds."""

    fk: LimbFK
    redraw: Any  # a ``Redraw`` of the objective of its training
    film: OpenFilm
    encode: Callable[[Tensor], Tensor]  # what ``redraw`` does with the drawn frames
    # An ``EventTable`` for the conditions that learn the contacts, and for a training
    # whose objective needs more, what has that as well.
    events: Any = None


def dropout_state(device: torch.device) -> Tensor:
    if device.type == "cuda":
        return torch.cuda.get_rng_state(device)
    return torch.get_rng_state()


def set_dropout_state(state: Tensor, device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.set_rng_state(state, device)
    else:
        torch.set_rng_state(state)


def read(path: Path, cfg: Common, identity: Row, device: torch.device) -> Row:
    """A checkpoint of this configuration and these data, on the CPU."""
    saved: Row = torch.load(path, map_location="cpu", weights_only=True)
    expected = dict(
        config=cfg.record(),
        dataset=identity,
        torch=str(torch.__version__),
        device=device.type,
    )
    wrong = [key for key, value in expected.items() if saved.get(key) != value]
    if wrong or not 0 < saved["step"] <= cfg.total:
        raise ValueError(f"{path.name}: another {wrong or 'number of updates'}")
    return saved


def resumable(
    path: Path, cfg: Common, identity: Row, commit: str, device: torch.device
) -> Row:
    """A checkpoint that the same code can go on from."""
    saved = read(path, cfg, identity, device)
    if saved["commit"] != commit:
        raise ValueError(f"The checkpoint is of another commit: {saved['commit']}")
    if saved["step"] == cfg.total:
        raise ValueError("Training already finished")
    return saved


def saved_statistics(saved: Row) -> Statistics:
    return Statistics(Scene(*saved["mean"]), Scene(*saved["std"]))


def averaged(
    network: Network,
    path: Path,
    cfg: Common,
    identity: Row,
    device: torch.device,
    decay: float,
    updates: int | None = None,
) -> tuple[Network, Statistics, Row]:
    """``network`` with the averaged weights of a run that has made all of its updates,
    or ``updates``."""
    saved = read(path, cfg, identity, device)
    expected = updates or cfg.total
    if saved["step"] != expected:
        raise ValueError(f"Update {saved['step']}, not {expected}: not finished")
    network.load_state_dict(saved["averages"][str(decay)], strict=True)
    network.to(device).requires_grad_(False)
    return network, saved_statistics(saved).to(device), saved


def finished(
    path: Path,
    cfg: Config,
    identity: Row,
    device: torch.device,
    decay: float,
    updates: int | None = None,
) -> tuple[SceneNetwork, Statistics, Row]:
    """Of the conditions in ``config``."""
    return averaged(SceneNetwork(cfg), path, cfg, identity, device, decay, updates)


def watched(cfg: Config, name: str) -> list[Draw]:
    """The same times at every validation. Without a drawing no frames are read."""
    return [
        d if d.kind == "alone" else d._replace(kind="projected")
        for d in draws(cfg, f"validation:{name}")
    ]


class BaseLearner(ABC, Generic[Settings]):
    """A network in training, with all that its updates change.

    Dropout draws from the one generator of the process. The networks that train side by
    side use it in turns, and each goes on where its own last turn has ended.
    """

    def __init__(
        self, cfg: Settings, data: Dataset, device: torch.device, parts: Parts
    ):
        """Everything that the seed of the run fixes before its first update."""
        torch.manual_seed(cfg.seed)
        self.stats = data.stats or statistics(data.train)
        self.cfg, self.device = cfg, device
        network = self.new_network().to(device)
        rng = torch.Generator(device=device).manual_seed(cfg.seed)
        self.updater = self.new_updater(
            network,
            parts.fk.to(device),
            self.stats.to(device),
            rng,
            parts.redraw,
            parts.events,
        )
        self.dropout = dropout_state(device)
        self.pictures = 0  # updates that changed the weights behind a drawing

    @abstractmethod
    def new_network(self) -> Tokens:
        """Its weights are the first thing that the seed of the run draws."""

    @abstractmethod
    def new_updater(self, network: Any, *args: Any) -> BaseUpdater[Any]:
        """What changes the network, see ``updater``."""

    @abstractmethod
    def order(self, views: int, start: int) -> Iterator[Step]:
        """The updates after ``start`` ones, see ``order.steps``."""

    @abstractmethod
    def watch(self, example: Example, rng: torch.Generator) -> dict[str, Tensor]:
        """The losses of a view of the validation, at the same draws every time."""

    @contextmanager
    def turn(self) -> Iterator[BaseUpdater[Any]]:
        set_dropout_state(self.dropout, self.device)
        yield self.updater
        self.dropout = dropout_state(self.device)

    def reads(self, example: Example) -> Example:
        """What its network gets of the view that was read for an update."""
        return example

    def plan(self, step: Step) -> list[Any]:
        """Its own draws of an update that others make, too."""
        found: list[Any] = step.draws
        return found

    def go_on(self, saved: Row) -> None:
        if not same_statistics(saved_statistics(saved), self.stats):
            raise ValueError("The checkpoint and the dataset have different statistics")
        updater = self.updater
        updater.network.load_state_dict(saved["model"], strict=True)
        updater.optimizer.load_state_dict(saved["optimizer"])
        updater.averages.load_state_dict(saved["averages"])
        updater.rng.set_state(saved["rng"])
        updater.done = saved["step"]
        self.dropout = saved["dropout_rng"]
        self.pictures = saved["updates_with_drawing"]

    def state(self) -> Row:
        updater = self.updater
        return dict(
            step=updater.done,
            model=updater.network.state_dict(),
            optimizer=updater.optimizer.state_dict(),
            averages=updater.averages.state_dict(),
            rng=updater.rng.get_state(),
            dropout_rng=self.dropout,
            mean=tuple(x.cpu() for x in self.stats.mean),
            std=tuple(x.cpu() for x in self.stats.std),
            updates_with_drawing=self.pictures,
        )


class Learner(BaseLearner[Config]):
    """Of the conditions in ``config``."""

    def new_network(self) -> SceneNetwork:
        return SceneNetwork(self.cfg)

    def new_updater(self, network: SceneNetwork, *args: Any) -> Updater:
        return Updater(network, *args)

    def order(self, views: int, start: int) -> Iterator[Step]:
        found: Iterator[Step] = steps(self.cfg, views, start)
        return found

    def plan(self, step: Step) -> list[Draw]:
        found: list[Draw] = under(self.cfg, step.draws)
        return found

    def watch(self, example: Example, rng: torch.Generator) -> dict[str, Tensor]:
        updater = self.updater
        result = losses(
            updater.network,
            updater.fk,
            example,
            updater.stats,
            watched(self.cfg, example.name),
            rng,
            updater.redraw,
            None,
            None if updater.events is None else updater.events.of(example),
            regularized=False,
        )
        found: dict[str, Tensor] = described(result)
        return found


def monitor(
    learners: Sequence[BaseLearner[Any]], examples: Iterable[Example]
) -> list[dict[str, float]]:
    """The losses of the live weights, at fixed times and noise. Chooses nothing."""
    found: list[list[dict[str, Tensor]]] = [[] for _ in learners]
    generators = [
        torch.Generator(device=x.device).manual_seed(x.cfg.seed) for x in learners
    ]
    with torch.no_grad():
        for example in examples:
            loaded = example.loaded()
            for learner, rng, rows in zip(learners, generators, found, strict=True):
                with learner.turn():
                    rows.append(learner.watch(learner.reads(loaded), rng))
    return [means_of(rows) for rows in found]


def means_of(rows: Sequence[dict[str, Tensor]]) -> dict[str, float]:
    """Over the views. One may have drawn four times without feedback, and then has no
    second loss."""
    names = sorted({key for row in rows for key in row})
    result: dict[str, float] = numbers(
        {n: torch.stack([r[n] for r in rows if n in r]).mean() for n in names}
    )
    return result


def updates(
    learners: Sequence[BaseLearner[Any]], data: Dataset, order: Order, film: Film
) -> Iterator[list[Row]]:
    """Every update by each of ``learners`` in turn, from one read of its view. ``order``
    is that of the first one, see ``leading``. The row of each has the whole wait."""
    for item in supply(data, order, film, learners[0].device):
        frames = item.frames

        def picture(frames: Tensor | None = frames) -> Tensor:
            assert frames is not None
            return frames

        waited = sum(item.row[key] for key in WAITS)
        rows = []
        for learner in learners:
            with learner.turn() as updater:
                if item.step.done != updater.done:
                    raise RuntimeError(
                        f"Update {updater.done + 1} got that of {item.step}"
                    )
                example, plan = learner.reads(item.example), learner.plan(item.step)
                row = updater.step(example, picture, plan=plan)
            # They need not wait on the GPU while others make their update.
            updater.optimizer.zero_grad()
            learner.pictures += row["redrawn"]
            row["updates_with_drawing"] = learner.pictures
            rows.append(row | item.row | dict(seconds=row["seconds"] + waited))
        yield rows


@dataclass(frozen=True)
class Condition(Generic[Settings]):
    """One of the trainings of a process. Most often it is the only one."""

    cfg: Settings
    parts: Parts
    place: str = ""  # the directory of its files among the outputs
    resume: Path | None = None
    learner: type[BaseLearner[Any]] = Learner


def ready(
    conditions: Sequence[Condition], data: Dataset, commit: str, device: torch.device
) -> list[BaseLearner[Any]]:
    """At their first update, or all at the one after their checkpoints."""
    learners = []
    for c in conditions:
        learner = c.learner(c.cfg, data, device, c.parts)
        if c.resume is not None:
            learner.go_on(resumable(c.resume, c.cfg, data.identity, commit, device))
        learners.append(learner)
    require_same_update([(x.cfg, x.updater.done) for x in learners])
    return learners


def require_same_update(found: Sequence[tuple[Common, int]]) -> None:
    if len({done for _, done in found}) != 1:
        text = ", ".join(f"{cfg.name} after {done}" for cfg, done in found)
        raise ValueError(f"They go on together or not at all: {text} updates")


def train(
    conditions: Sequence[Condition],
    data: Dataset,
    store: ArtifactStore,
    commit: str,
    device: torch.device,
    saving: Callable[..., Saver] = Saver,
) -> list[Row]:
    """Each of ``conditions`` as if it were alone, bit for bit, and with files of its own.

    They share what is read for an update, and the wait for it. Only the check before the
    training has another way of ``saving``.
    """
    for c in conditions:
        c.cfg.require_decided()
    if not data.train or not data.val or len(data.train) % 2:
        raise ValueError("Expected the views, the mirrored ones and a validation")
    count = len(data.train) // 2
    cfg = leading([c.cfg for c in conditions])
    roots = [store.local_root / c.place for c in conditions]
    for root in roots:
        (root / LAST.parent).mkdir(parents=True, exist_ok=False)
    learners = ready(conditions, data, commit, device)
    start = learners[0].updater.done

    def provenance(learner: BaseLearner[Any]) -> Row:
        return dict(
            config=learner.cfg.record(),
            commit=commit,
            dataset=data.identity,
            torch=str(torch.__version__),
            device=device.type,
        )

    def beside(learner: BaseLearner[Any]) -> list[str]:
        return [other.cfg.name for other in learners if other is not learner]

    disk = None if data.staging is None else data.staging.disk
    settings = [
        save_json(
            dict(**provenance(learner), start=start, beside=beside(learner)),
            root / "config.json",
        )
        for learner, root in zip(learners, roots, strict=True)
    ]
    send(store, settings, None if disk is None else disk.progress)
    saver = saving(store, roots, cfg.checkpoint_every, disk)

    def order() -> Iterator[Step]:
        return islice(learners[0].order(count, start), cfg.total - start)

    film = conditions[0].parts.film([e.row for e in data.train[:count]])
    totals = dict.fromkeys(("feature_bytes", *WAITS), 0.0)
    from_disk: list[Row] = []
    outlook = None if data.ends is None else Outlook(start, cfg.total, data.ends)
    with saver:
        for rows in updates(learners, data, order, film):
            first = rows[0]  # what was read is the same in all of them
            step, last = first["step"], first["step"] == cfg.total
            for key in totals:
                totals[key] += first[key]
            if "disk_bytes" in first:
                from_disk.append(
                    {k: v for k, v in first.items() if k.startswith("disk_")}
                )
            validate = step % cfg.validate_every == 0 or last
            save = step % cfg.checkpoint_every == 0 or last
            if validate:
                for row, found in zip(rows, monitor(learners, data.val), strict=True):
                    row["val"] = found
            news = saver.news()
            if outlook is not None and (expected := outlook.after(step)):
                news["outlook"] = expected
            for learner, root, row in zip(learners, roots, rows, strict=True):
                row |= news
                line = json.dumps(row, allow_nan=False)
                with (root / LOG).open("a") as f:
                    print(line, file=f)
                if step <= 10 or validate or save:
                    name = f"{learner.cfg.name}: " if len(learners) > 1 else ""
                    print(name + line, flush=True)
            if save:
                saver.save([provenance(x) | x.state() for x in learners], last=last)
    shared = dict(
        checkpoints_not_sent=saver.unsent,
        checkpoints_stopped_seconds=saver.stopped_seconds,
        film=dict(film.totals),
        **totals,
        **(
            dict(disk=reading(from_disk), all_reads=disk.totals())
            if disk is not None
            else {}
        ),
    )
    return [
        dict(
            final=row,
            updates_with_drawing=learner.pictures,
            **shared,
            beside=beside(learner),
            parameters=sum(p.numel() for p in learner.updater.network.parameters()),
            checkpoint_sha256=file_sha256(root / LAST),
        )
        for row, learner, root in zip(rows, learners, roots, strict=True)
    ]
