"""How fast the shared disk gives what the run reads, for some minutes.

``ahead`` is the way of the run: its order, its buffers, ``supply`` and the films. Only
the updates are missing, so the disk is all that it waits for. ``one by one`` starts a
file after the end of the one before it. They take turns, because others use the disk
too. No file is read twice, and none that the trial has read already.
"""

from __future__ import annotations

import time
from collections.abc import Collection, Iterator, Sequence
from contextlib import closing
from itertools import islice
from math import prod

import torch

from ..allmatch.placement import split
from ..features.inputs import Row
from ..redraw.film import Film
from ..training.data import Dataset
from ..training.disk import SharedDisk, Staging, each, inspect, load, reading
from ..training.pinned import GB
from .config import Config
from .data import Grids, Views
from .order import Step, steps
from .scope import BUFFERS
from .supply import supply

# With the bytes of its grids. At 100 MB/s these are six minutes.
ROUNDS = (("ahead", 13 * GB), ("one by one", 5 * GB)) * 2


def left_on_disk(
    cfg: Config,
    rows: Sequence[Row],
    val: Sequence[Row],
    ram: int,
    read: Collection[str],
) -> Iterator[Step]:
    """The updates of the run whose grids are on the disk, in its order. Each view comes
    once, as it is or mirrored, and none whose file is in ``read``."""

    def elements(some: Sequence[Row]) -> list[int]:
        return [prod(cfg.features.shape(row["frames"])) for row in some]

    there = set(split(elements(rows), max(elements(val)), 0, ram, BUFFERS)[2])
    count = len(rows) // 2
    seen: set[str] = set()
    for step in islice(steps(cfg, count), cfg.total):
        name = rows[step.view]["file"]
        if step.view + count * step.mirrored in there and name not in {*read, *seen}:
            seen.add(name)
            yield step


def measure(
    cfg: Config,
    data: Views,
    ram: int,
    read: Collection[str],
    disk: SharedDisk,
    device: torch.device,
) -> list[Row]:
    """``cfg``, ``data`` and ``ram`` are those of the run."""
    grids = Grids(data, cfg)
    rows, val = data.training_rows()
    left, found = left_on_disk(cfg, rows, val, ram, read), []
    for name, size in ROUNDS:
        chosen, taken = [], 0
        while taken < size:
            step = next(left, None)
            if step is None:
                raise ValueError(f"No unread view left for {name!r}")
            chosen.append(step)
            shape = cfg.features.shape(rows[step.view]["frames"])
            taken += prod(shape) * int(torch.bfloat16.itemsize)
        found.append(
            dict(way=name, **_round(name, chosen, rows, data, grids, disk, device))
        )
        print(found[-1], flush=True)
    return found


def _round(
    name: str,
    chosen: Sequence[Step],
    rows: Sequence[Row],
    data: Views,
    grids: Grids,
    disk: SharedDisk,
    device: torch.device,
) -> Row:
    count = len(rows) // 2
    plain = [rows[step.view] for step in chosen]
    views = [
        data.view(row)
        for row in (*plain, *(rows[step.view + count] for step in chosen))
    ]
    files = [grids.find(view.row, view.table).file for view in views]
    heads = each(lambda file: inspect(file, disk), files)
    train = [
        v.example(f, h).open() for v, f, h in zip(views, files, heads, strict=True)
    ]
    order = [step._replace(view=i) for i, step in enumerate(chosen)]
    film = Film(data.frames, plain, disk, device)
    largest = max(head.elements for head in heads)
    staging = Staging(largest, disk, pin=device.type == "cuda", buffers=BUFFERS)

    before, busy, repeated = disk.bytes, disk.busy_seconds(), disk.repeated
    start, cpu = time.monotonic(), time.process_time()
    info: Row = {}
    if name == "ahead":
        dataset = Dataset(train, [], {}, pinned=True, staging=staging)
        with closing(supply(dataset, lambda: order, film, device)) as supplied:
            info["grids"] = reading([item.row for item in supplied])
    else:
        for step in order:
            grid = heads[step.view + len(order) * step.mirrored]
            load(grid, staging.slots[0][: grid.elements])
            if step.redrawn:
                with closing(film(iter([step]))) as films:
                    next(films)
    seconds, busy = time.monotonic() - start, disk.busy_seconds() - busy
    size = disk.bytes - before
    return dict(
        files=len(order) + int(film.totals["films"]),
        bytes=size,
        seconds=seconds,
        mb_per_s=size / 1e6 / seconds,
        busy_mb_per_s=size / 1e6 / busy,
        cpu_seconds=time.process_time() - cpu,
        readers=disk.readers,
        buffers=len(staging.slots),
        repeated_reads=disk.repeated - repeated,
        film=dict(film.totals),
        **info,
    )
