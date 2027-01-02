"""Several generations of every view in one pass, and what all their steps have said.

The steps that two conditions share are made once, see ``conditions.tree``: so both have
the same numbers until they read something else, whatever the GPU rounds.

    identity.json          what all files of the directory are of
    statistics.npz         of the network, to read its losses again
    SET/VIEW.npz           by node: the estimate, how sure it is, and the other scores
    SET/VIEW.json          the nodes with their seconds and memory, and the nodes of every
                           condition. It comes last, so a view that has it is complete

A job that has ended early goes on where it was: the next one of the same identity makes
the views that are missing. What belongs to another commit, to other weights or to other
conditions has another identity, and never lands in the same directory.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
from torch import Tensor

from src.tennis_scene.analytics.ingest.input_files import file_sha256, json_object
from src.utils.io import save_json_atomic

from ..features.inputs import Row
from ..models.state import Scene, Statistics
from ..models.transformer import PlayerSlots
from ..selfcorrect.network import JOINTS, Events, present
from ..selfcorrect.objective import clip_of
from ..selfcorrect.run import Parts
from ..selfcorrect.score import films_of
from ..training.data import Example
from .conditions import Condition, Node, tree
from .network import SceneNetwork
from .sampler import Step, Steps

IDENTITY, STATISTICS = "identity.json", "statistics.npz"
# The state after the last step is its estimate. Metres, and what the rotations have.
SAME_END = 1e-4


class Meter:
    """The seconds and the peak of the memory of one part after another."""

    def __init__(self, device: torch.device):
        self.device, self.cuda = device, device.type == "cuda"

    def start(self) -> None:
        if self.cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        self.began = time.perf_counter()

    def stop(self) -> tuple[float, int]:
        if not self.cuda:
            return time.perf_counter() - self.began, 0
        torch.cuda.synchronize(self.device)
        seconds = time.perf_counter() - self.began
        return seconds, torch.cuda.max_memory_allocated(self.device)


def walk(
    steps: Steps, nodes: Sequence[Node], device: torch.device
) -> Iterator[tuple[Step, Row]]:
    """Every node in order, with what it took. The clock stands while a drawing or a step
    is made, and not while its numbers go to the CPU."""
    meter, last = Meter(device), steps.network.cfg.steps
    places = []  # after 0, 1, ... steps of the present way
    for node in nodes:
        if node.parent is None:
            places = [steps.begin(node.seed)]
        del places[node.number :]
        before, read, cost = places[-1], node.read, Row()
        picture: Tensor | None = None
        if read is not None and read.redrawn:
            meter.start()
            picture = steps.drawing(before)
            cost["redraw_seconds"], cost["redraw_peak"] = meter.stop()
        meter.start()
        place = steps.take(before, read, picture)
        cost["step_seconds"], cost["step_peak"] = meter.stop()
        del picture
        places.append(place)
        step = steps.told(place, read)
        if node.number == last:
            for a, b in zip(steps.scene(place), step.estimate, strict=True):
                if (a - b).abs().max() > SAME_END:
                    raise ValueError(
                        "The path does not end where its last step has seen"
                    )
        yield step, cost


class Kept(NamedTuple):
    """What is kept of N steps of a view with F frames and P players on the court."""

    ball: np.ndarray  # N,F,3: metres
    players: np.ndarray  # N,F,P,135
    static: np.ndarray  # N,P,11
    log_variance: np.ndarray  # N,F,1+22P,2, in half precision: 0.002 of +-4.2
    logits: np.ndarray  # N,F,3
    until: np.ndarray  # N,F,3: seconds
    hitter: np.ndarray  # N,F,P
    feet: np.ndarray  # N,F,P,2,3

    @classmethod
    def empty(cls, nodes: int, frames: int, players: int) -> Kept:
        def array(*shape: int, dtype: type = np.float32) -> np.ndarray:
            return np.full((nodes, *shape), np.nan, dtype)

        return cls(
            array(frames, 3),
            array(frames, players, 135),
            array(players, 11),
            array(frames, 1 + JOINTS * players, 2, dtype=np.float16),
            array(frames, 3),
            array(frames, 3),
            array(frames, players),
            array(frames, players, 2, 3),
        )

    def put(self, i: int, step: Step) -> None:
        parts = (*step.estimate, step.log_variance, *step.events, step.feet)
        for array, x in zip(self, parts, strict=True):
            array[i] = x.float().numpy()

    def of(self, nodes: Sequence[int]) -> Kept:
        return Kept(*(x[list(nodes)] for x in self))

    def scenes(self) -> Scene:
        """N,... with the players on the court."""
        return Scene(*(torch.from_numpy(x) for x in self[:3]))

    def events(self, i: int) -> Events:
        return Events(
            *(torch.from_numpy(x[i]) for x in (self.logits, self.until, self.hitter))
        )


def written(path: Path, arrays: Mapping[str, Any]) -> Path:
    """The whole file or none."""
    partial = path.with_suffix(".partial")
    with partial.open("wb") as file:
        np.savez(file, **arrays)
        file.flush()
        os.fsync(file.fileno())
    os.replace(partial, path)
    return path


def open_directory(place: Path, identity: Row, stats: Statistics) -> None:
    """New, or the one that an earlier job of the same identity has left."""
    place.mkdir(parents=True, exist_ok=True)
    path = place / IDENTITY
    if path.exists():
        if json_object(path.read_bytes(), "identity") != identity:
            raise ValueError(f"{place}: made for something else")
        return
    # A job may have ended before it could write the identity, which comes last.
    if {p.stem for p in place.iterdir()} - {Path(STATISTICS).stem, path.stem}:
        raise ValueError(f"{place}: files that nothing tells about")
    names = dict(mean=stats.mean, std=stats.std)
    written(
        place / STATISTICS,
        {
            f"{name}_{part}": x.cpu().numpy()
            for name, scene in names.items()
            for part, x in scene._asdict().items()
        },
    )
    save_json_atomic(identity, path)


def statistics_in(place: Path) -> Statistics:
    with np.load(place / STATISTICS, allow_pickle=False) as z:
        mean, std = (
            Scene(*(torch.from_numpy(z[f"{name}_{part}"]) for part in Scene._fields))
            for name in ("mean", "std")
        )
    return Statistics(mean, std)


def record_of(place: Path, part: str, file: str) -> Row | None:
    """None if the view is not complete."""
    path = (place / part / file).with_suffix(".json")
    if not path.exists():
        return None
    found: Row = json_object(path.read_bytes(), "view")
    if (place / part / file).stat().st_size != found["bytes"]:
        raise ValueError(f"{file}: not the file that was written")
    return found


def load(place: Path, part: str, file: str) -> tuple[Row, Kept]:
    record, path = record_of(place, part, file), place / part / file
    if record is None:
        raise FileNotFoundError(f"{path}: not complete")
    if file_sha256(path) != record["sha256"]:
        raise ValueError(f"{path}: not the file that was written")
    with np.load(path, allow_pickle=False) as z:
        return record, Kept(**dict(z))


def generate(
    network: SceneNetwork,
    stats: Statistics,
    sets: Mapping[str, Sequence[Example]],
    parts: Parts,
    conditions: Sequence[Condition],
    place: Path,
) -> Row:
    """What is missing of the directory ``place``, see ``open_directory``. The longest view
    comes first: if the memory is not enough, this is the one that tells."""
    device = next(network.parameters()).device
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    nodes, paths = tree(conditions, network.cfg.steps)
    views = [(part, e) for part, examples in sets.items() for e in examples]
    if any(e.row["split"] != "val" for _, e in views):
        raise ValueError("Only views that train nothing are generated")
    for part in sets:
        (place / part).mkdir(exist_ok=True)
    left = [v for v in views if record_of(place, v[0], v[1].row["file"]) is None]
    left.sort(key=lambda v: (-v[1].frames, v[0], v[1].name))
    print(
        f"{len(left)} of {len(views)} views to make, {len(nodes)} steps each",
        flush=True,
    )
    if not left:
        return dict(views=len(views), made=0, nodes=len(nodes))
    visual = any(n.read is not None and n.read.redrawn for n in nodes)
    meter = Meter(device)
    with closing(films_of([e for _, e in left], parts, visual)) as films:
        for (part, e), frames in zip(left, films, strict=True):
            began = time.monotonic()
            clip = clip_of(e.loaded(), stats, device)
            film = None if frames is None else (lambda frames=frames: frames)
            meter.start()
            steps = Steps(network, parts.fk, clip, e.frames, parts.redraw, film)
            video, _ = meter.stop()
            slots: PlayerSlots = clip.slots
            kept = Kept.empty(len(nodes), e.frames, len(present(slots)))
            rows = []
            for i, (step, cost) in enumerate(walk(steps, nodes, device)):
                kept.put(i, step)
                rows.append(
                    nodes[i]._asdict()
                    | dict(read=step.read and step.read._asdict())
                    | cost
                )
            path = written(place / part / e.row["file"], kept._asdict())
            record = dict(
                clip=e.row["clip"],
                camera=e.row["camera"],
                frames=e.frames,
                slots=list(slots),
                gpu=gpu,
                bytes=path.stat().st_size,
                sha256=file_sha256(path),
                video_seconds=video,  # once for every condition
                # On the GPU all along, where a generation without drawings has none.
                film_bytes=0 if frames is None else frames.untyped_storage().nbytes(),
                nodes=rows,
                conditions=paths,
            )
            save_json_atomic(record, path.with_suffix(".json"))
            print(f"{part} {e.name}: {time.monotonic() - began:.1f} s", flush=True)
    return dict(views=len(views), made=len(left), nodes=len(nodes))
