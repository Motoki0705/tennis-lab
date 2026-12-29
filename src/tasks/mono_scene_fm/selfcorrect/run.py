"""The run: its updates in order, its checkpoints, and going on from one of them.

A restart writes to a fresh run. It takes up the weights, both optimizers, the averages
and the random numbers where the checkpoint left them, and the rest follows from the
configuration and the number of the update.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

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
from ..training.saving import LAST, Saver, send
from .config import Config
from .contacts import EventTable
from .network import SceneNetwork
from .objective import Redraw, described, losses
from .order import Step, steps
from .schedule import Draw, draws
from .supply import Film, OpenFilm, Order, supply
from .updater import Updater

WAITS = ("prefetch_wait_seconds", "film_wait_seconds")


@dataclass(frozen=True)
class Parts:
    """The frozen things of a process that no checkpoint holds."""

    fk: LimbFK
    redraw: Redraw
    film: OpenFilm
    encode: Callable[[Tensor], Tensor]  # what ``redraw`` does with the drawn frames
    events: EventTable | None = None  # for the conditions that learn the contacts


def dropout_state(device: torch.device) -> Tensor:
    if device.type == "cuda":
        return torch.cuda.get_rng_state(device)
    return torch.get_rng_state()


def set_dropout_state(state: Tensor, device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.set_rng_state(state, device)
    else:
        torch.set_rng_state(state)


def read(path: Path, cfg: Config, identity: Row, device: torch.device) -> Row:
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
    path: Path, cfg: Config, identity: Row, commit: str, device: torch.device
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


def finished(
    path: Path, cfg: Config, identity: Row, device: torch.device, decay: float
) -> tuple[SceneNetwork, Statistics, Row]:
    """The averaged network of a run that has made all of its updates."""
    saved = read(path, cfg, identity, device)
    if saved["step"] != cfg.total:
        raise ValueError(f"Update {saved['step']} of {cfg.total}: not finished")
    network = SceneNetwork(cfg)
    network.load_state_dict(saved["averages"][str(decay)], strict=True)
    network.to(device).requires_grad_(False)
    return network, saved_statistics(saved).to(device), saved


def watched(cfg: Config, name: str) -> list[Draw]:
    """The same times at every validation. Without a drawing no frames are read."""
    return [
        d if d.kind == "alone" else d._replace(kind="projected")
        for d in draws(cfg, f"validation:{name}")
    ]


def monitor(
    network: SceneNetwork,
    stats: Statistics,
    examples: Iterable[Example],
    device: torch.device,
    parts: Parts,
) -> dict[str, float]:
    """The losses of the live weights, at fixed times and noise. Chooses nothing."""
    rng = torch.Generator(device=device).manual_seed(network.cfg.seed)
    rows = []
    with torch.no_grad():
        for example in examples:
            found = losses(
                network,
                parts.fk,
                example.loaded(),
                stats,
                watched(network.cfg, example.name),
                rng,
                parts.redraw,
                None,
                None if parts.events is None else parts.events.of(example),
                regularized=False,
            )
            rows.append(described(found))
    # A view may have drawn four times without feedback, and then has no second loss.
    names = sorted({key for row in rows for key in row})
    means = {n: torch.stack([r[n] for r in rows if n in r]).mean() for n in names}
    result: dict[str, float] = numbers(means)
    return result


def updates(updater: Updater, data: Dataset, order: Order, film: Film) -> Iterator[Row]:
    for item in supply(data, order, film, updater.rng.device):
        if item.step.done != updater.done:
            raise RuntimeError(f"Update {updater.done + 1} got that of {item.step}")
        frames = item.frames

        def picture(frames: Tensor | None = frames) -> Tensor:
            assert frames is not None
            return frames

        row = updater.step(item.example, picture, plan=item.step.draws)
        waited = sum(item.row[key] for key in WAITS)
        yield row | item.row | dict(seconds=row["seconds"] + waited)


def begin(
    cfg: Config, data: Dataset, device: torch.device, parts: Parts
) -> tuple[Updater, Statistics]:
    """Everything that the seed of the run fixes before its first update."""
    torch.manual_seed(cfg.seed)
    stats = data.stats or statistics(data.train)
    network = SceneNetwork(cfg).to(device)
    rng = torch.Generator(device=device).manual_seed(cfg.seed)
    fk = parts.fk.to(device)
    updater = Updater(network, fk, stats.to(device), rng, parts.redraw, parts.events)
    return updater, stats


def go_on(updater: Updater, saved: Row) -> None:
    device = updater.rng.device
    updater.network.load_state_dict(saved["model"], strict=True)
    updater.optimizer.load_state_dict(saved["optimizer"])
    updater.averages.load_state_dict(saved["averages"])
    updater.rng.set_state(saved["rng"])
    set_dropout_state(saved["dropout_rng"], device)
    updater.done = saved["step"]


def train(
    cfg: Config,
    data: Dataset,
    store: ArtifactStore,
    commit: str,
    device: torch.device,
    resume: Path | None = None,
    *,
    parts: Parts,
) -> Row:
    if not data.train or not data.val or len(data.train) % 2:
        raise ValueError("Expected the views, the mirrored ones and a validation")
    count = len(data.train) // 2
    root = store.local_root
    (root / LAST.parent).mkdir(parents=True, exist_ok=False)
    updater, stats = begin(cfg, data, device, parts)
    pictures = 0  # updates that changed the weights behind a drawing
    if resume is not None:
        saved = resumable(resume, cfg, data.identity, commit, device)
        if not same_statistics(saved_statistics(saved), stats):
            raise ValueError("The checkpoint and the dataset have different statistics")
        go_on(updater, saved)
        pictures = saved["updates_with_drawing"]
        del saved
    start = updater.done
    provenance = dict(
        config=cfg.record(),
        commit=commit,
        dataset=data.identity,
        torch=str(torch.__version__),
        device=device.type,
    )
    disk = None if data.staging is None else data.staging.disk
    send(
        store,
        [save_json(dict(**provenance, start=start), root / "config.json")],
        None if disk is None else disk.progress,
    )
    log = root / "logs/version_0/metrics.jsonl"
    saver = Saver(store, log, cfg.checkpoint_every, disk)

    def order() -> Iterator[Step]:
        return islice(steps(cfg, count, start), cfg.total - start)

    film = parts.film([e.row for e in data.train[:count]])
    totals = dict.fromkeys(("feature_bytes", *WAITS), 0.0)
    from_disk: list[Row] = []
    outlook = None if data.ends is None else Outlook(start, cfg.total, data.ends)
    with saver:
        for row in updates(updater, data, order, film):
            step, last = row["step"], row["step"] == cfg.total
            pictures += row["redrawn"]
            row["updates_with_drawing"] = pictures
            for key in totals:
                totals[key] += row[key]
            if "disk_bytes" in row:
                from_disk.append(
                    {k: v for k, v in row.items() if k.startswith("disk_")}
                )
            validate = step % cfg.validate_every == 0 or last
            save = step % cfg.checkpoint_every == 0 or last
            if validate:
                row["val"] = monitor(
                    updater.network, updater.stats, data.val, device, parts
                )
            row |= saver.news()
            if outlook is not None and (expected := outlook.after(step)):
                row["outlook"] = expected
            line = json.dumps(row, allow_nan=False)
            with log.open("a") as f:
                print(line, file=f)
            if step <= 10 or validate or save:
                print(line, flush=True)
            if save:
                state = dict(
                    **provenance,
                    step=step,
                    model=updater.network.state_dict(),
                    optimizer=updater.optimizer.state_dict(),
                    averages=updater.averages.state_dict(),
                    rng=updater.rng.get_state(),
                    dropout_rng=dropout_state(device),
                    mean=tuple(x.cpu() for x in stats.mean),
                    std=tuple(x.cpu() for x in stats.std),
                    updates_with_drawing=pictures,
                )
                saver.save(state, last=last)
    return dict(
        final=row,
        updates_with_drawing=pictures,
        checkpoints_not_sent=saver.unsent,
        checkpoints_stopped_seconds=saver.stopped_seconds,
        film=dict(film.totals),
        **totals,
        **(
            dict(disk=reading(from_disk), all_reads=disk.totals())
            if disk is not None
            else {}
        ),
        parameters=sum(p.numel() for p in updater.network.parameters()),
        checkpoint_sha256=file_sha256(root / LAST),
    )
