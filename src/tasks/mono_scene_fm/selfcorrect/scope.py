"""How much a job takes: the whole run, or a few views to try all of its code.

Both go the same way through ``job``, which does not know which one it is. Everything
that differs between them is a value here. The trial exists to find errors on the server
before the run reads 230 GB. Its weights are never scored for the study, and are deleted.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

import numpy as np

from src.utils.artifact_store import RcloneArtifactStore

from ..allmatch.data import Features
from ..allmatch.inputs import occupied
from ..features.inputs import Row
from ..training.pinned import GB
from ..training.saving import LAST
from .config import CONDITIONS, SMOKE, Common, Config, load
from .data import Views
from .objective import RECOMPUTE_FROM
from .score import OTHERS, REGISTERED, Sampler

Settings = TypeVar("Settings", bound=Common)

# Grids that are read ahead of the updates. They differ in size, and so do the seconds of
# the updates. In a simulation of the run with a disk that is just as fast as it needs on
# average, 3 buffers wait a sixth of the time, and 8 a twelfth.
BUFFERS = 8
# Of the trial. The restart takes 8 of them. With fewer, all grids would need less room
# than the longest ones with the buffers for the others, and none would stay on disk.
CLIPS = 14
USUAL_FRAMES = 301
SMOKE_RAM = 34 * GB  # 12 grids and the buffers for the other 16


def largest(sizes: Sequence[tuple[int, int]]) -> list[int]:
    """Positions of the largest views with either number of players, and of the largest
    one that keeps everything for the backward pass. ``sizes`` are times and players."""
    found = []
    for name, belongs in dict(
        doubles=lambda frames, players: players == 4,
        singles=lambda frames, players: players == 2,
        kept=lambda frames, players: frames < RECOMPUTE_FROM,
    ).items():
        members = [i for i, size in enumerate(sizes) if belongs(*size)]
        if not members:
            raise ValueError(f"No view to try: {name}")
        found.append(max(members, key=lambda i: sizes[i][0] * (1 + sizes[i][1])))
    return list(dict.fromkeys(found))


def compared(rows: Sequence[Row], longest: bool) -> list[Row]:
    """The views whose stored features are made again before anything trains: the shortest
    one and a usual one, and the ``longest`` ones with either number of players."""
    chosen = [
        min(rows, key=lambda r: r["frames"]),
        min(rows, key=lambda r: abs(r["frames"] - USUAL_FRAMES)),
    ]
    for side in (2, 1) if longest else ():
        members = [r for r in rows if r["players_per_side"] == side]
        chosen.append(max(members, key=lambda r: r["frames"]))
    return list({row["file"]: row for row in chosen}.values())


def few(rows: Sequence[Row], count: int) -> list[Row]:
    """One view of each of ``count`` clips, by length and players alone: the largest ones,
    the shortest one, and others at even steps between them."""
    chosen = [rows[i] for i in largest([(r["frames"], sum(occupied(r))) for r in rows])]
    chosen.append(min(rows, key=lambda r: r["frames"]))
    taken = {r["clip"] for r in chosen}
    others = {r["clip"]: r for r in rows if r["clip"] not in taken}
    left = sorted(others.values(), key=lambda r: (-r["frames"], r["clip"]))
    if len(taken) != len(chosen) or len(taken) + len(left) < count:
        raise ValueError(f"Expected {count} clips to try")
    places = np.linspace(0, len(left) - 1, count - len(chosen)).round().astype(int)
    names = {r["file"] for r in (*chosen, *(left[i] for i in places))}
    return [r for r in rows if r["file"] in names]


def ends_of(rows: Sequence[Row]) -> list[Row]:
    """The shortest and the longest."""
    by_length = sorted(rows, key=lambda r: r["frames"])
    return [*by_length[:1], *by_length[1:][-1:]]


class FewViews(Views):
    clips = CLIPS

    def original_rows(self) -> tuple[list[Row], list[Row]]:
        train, val = super().original_rows()
        return few(train, self.clips), ends_of(val)

    def scored_rows(self) -> dict[str, list[Row]]:
        first, second = super().scored_rows().items()
        return {first[0]: ends_of(first[1])[-1:], second[0]: ends_of(second[1])}

    def identity(self, features: Features) -> Row:
        """Nothing that trains or scores on all views takes a checkpoint of these."""
        return super().identity(features) | dict(smoke=True)


class RecordsOnly(RcloneArtifactStore):
    """The checkpoints stay on the server, where the job deletes them at its end."""

    def publish_file(self, path: Path) -> None:
        if path.suffix != LAST.suffix:
            super().publish_file(path)


@dataclass(frozen=True)
class Scope(Generic[Settings]):
    cfg: Settings
    views: type[Views]
    # For the grids and all that is beside them. None: what the job has reserved for it.
    ram: int | None
    samplers: tuple[Sampler, ...]  # the first one is the result, the others its cost
    archive: type[RcloneArtifactStore]
    compare_longest: bool  # see ``compared``


def scope_of(name: str) -> Scope[Config]:
    if name in CONDITIONS:
        cfg = load(CONDITIONS[name])
        return Scope(
            cfg,
            Views,
            None,
            # Without a drawing there is no interval between two of them to change.
            (REGISTERED, *OTHERS) if cfg.visual else (REGISTERED,),
            RcloneArtifactStore,
            compare_longest=False,
        )
    if name != SMOKE:
        raise ValueError(f"Expected {', '.join((*CONDITIONS, SMOKE))}, not {name}")
    small = dict(
        name=SMOKE,
        draws_of=SMOKE,
        updates=80,
        warmup_updates=8,
        checkpoint_every=40,
        validate_every=40,
    )
    return Scope(
        load().model_copy(update=small),
        FewViews,
        SMOKE_RAM,
        (REGISTERED, Sampler(8, "middle")),
        RecordsOnly,
        compare_longest=True,
    )
