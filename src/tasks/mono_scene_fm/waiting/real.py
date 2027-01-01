"""How long real updates take and wait, from the BF16 grids and from their codes (#5089).

Short windows of the order of E035 stand for its stages. For each of them, this process
reads the grids that the whole run would hold in RAM, and a child makes the updates, from
each kind of grids in turns. What is on the disk, the buffers, the limit of the disk, the
network and its updates are those of the whole run. The weights are thrown away.

Every turn begins with empty buffers, like a window of ``windows``. No grid that was read
stays in the page cache, and the speed of the later turns shows whether that is so.

``--trial`` goes the same way in a few minutes, with the shortest views of three
recordings and with codes that it makes of them beside its outputs, and deletes.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack
from dataclasses import replace
from itertools import islice
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor
from torch.nn.attention import sdpa_kernel

from src.utils.io import save_json

from ..allmatch.data import Features, dataset
from ..allmatch.inputs import recording_of
from ..allmatch.job import job_end, job_memory, tell_stuck
from ..allmatch.placement import Loading, staging_bytes
from ..compression.cache import build
from ..compression.packed import Packed
from ..compression.speed import lossy
from ..features.inputs import Row
from ..models.state import Statistics
from ..selfcorrect.config import Config, load
from ..selfcorrect.data import Views
from ..selfcorrect.job import (
    BACKENDS,
    BESIDE_THE_GRIDS,
    commit,
    disk_of,
    open_parts,
    versions,
)
from ..selfcorrect.order import Step, steps
from ..selfcorrect.packed import open_grids
from ..selfcorrect.run import WAITS, Learner, updates
from ..selfcorrect.scope import BUFFERS
from ..training.data import Dataset
from ..training.disk import (
    MB_PER_S,
    DiskGrid,
    SharedDisk,
    each,
    inspect,
    reading,
)
from ..training.ending import guard
from ..training.features import elements
from ..training.pinned import budget, share
from ..training.placement import PreparedData, spawn_and_join
from ..training.usage import process_memory, watch
from .simulate import fixed

BF16 = "BF16"
ROOM = 229.52e9  # bytes of grids. In BF16 they are those that the run of E035 held
SPARE_SECONDS = 240  # for the end of the job
ROWS = "updates.jsonl"


class Window(NamedTuple):
    name: str
    first: int  # the number of its first update in the log of E035
    updates: int
    draws: (
        bool  # as E035 did. Else no estimate is drawn, as by a model without drawings
    )
    minutes: (
        float  # for all of its turns and for reading its grids, as ``plan`` expects
    )


# In the order of their worth. Each is the part of a window of ``windows.json`` whose
# bytes, reads and seconds are nearest to those of the whole one.
WINDOWS = (
    Window("fm usual", 1483, 200, False, 30),
    Window("ft usual", 40290, 120, True, 33),
    Window("fm longest wait", 450, 200, False, 30),
    Window("fm most bytes", 16526, 200, False, 30),
)


class Plan(NamedTuple):
    windows: tuple[Window, ...] = WINDOWS
    room: float = ROOM
    repeats: int = 3
    warm: int = 8  # updates before a window, which count for nothing
    filling: int = 20  # of a turn. Those after them are also counted by themselves
    mb_per_s: float = MB_PER_S


# The six grids have 91, 111 and 140 MB. Two of them stay in this room, or four as codes.
TRIAL = Plan(
    (
        Window("undrawn", 5, 6, False, 1),
        Window("drawn", 15, 6, True, 1),
        Window("too long", 25, 6, True, 10_000),
    ),
    room=300e6,
    repeats=2,
    warm=2,
    filling=2,
    mb_per_s=30.0,
)
TRIAL_VIEWS = 3


class TrialViews(Views):
    def original_rows(self) -> tuple[list[Row], list[Row]]:
        """The shortest ones, each of another recording. Some have two players, others
        four."""
        train, val = super().original_rows()
        train.sort(key=lambda row: (row["frames"], row["file"]), reverse=True)
        last = {recording_of(row["clip"]): row for row in train}  # the shortest
        return sorted(last.values(), key=lambda row: row["frames"])[:TRIAL_VIEWS], val


def trial_codes(
    data: Views, cfg: Config, scheme: str, root: Path, disk: SharedDisk
) -> None:
    """As ``selfcorrect.packed`` makes those of all views."""
    grids, (rows, _) = open_grids(data, cfg), data.training_rows()
    views = [data.view(row) for row in rows]
    files = [grids.find(view.row, view.table).file for view in views]
    build(root, scheme, grids.identity(), data.source.manifest_sha, files, disk, 1)


def undrawn(step: Step) -> Step:
    """Draws that would see a drawing see the projection alone."""
    return step._replace(
        draws=[
            d._replace(kind="projected") if d.kind == "redrawn" else d
            for d in step.draws
        ]
    )


def whole_run(cfg: Config, frames: Sequence[int], kind: str, room: float = ROOM) -> Row:
    """What a training on views of these lengths holds in ``room``, as the simulation has
    it, and the elements of a buffer for the others."""

    def size(frames: int) -> int:
        shape = tuple(cfg.features.shape(frames))
        packed = None if kind == BF16 else Packed(kind, shape, "")
        found: int = elements(shape, packed)
        return found

    sizes = [size(n) for n in frames]
    resident = fixed([2 * n for n in sizes], room)
    return dict(
        resident=resident,
        bytes=2 * sum(sizes[i] for i in resident),
        buffer=max((n for i, n in enumerate(sizes) if i not in resident), default=0),
    )


def prepare(
    plan: Plan,
    window: Window,
    sources: dict[str, Features],
    data: Views,
    stats: Statistics,
    cfg: Config,
    disk: SharedDisk,
    device: torch.device,
    resources: ExitStack,
) -> tuple[dict[str, PreparedData], list[Step], Row]:
    """The grids of each kind where the whole run has them, and the updates."""
    rows, _ = data.training_rows()
    count = len(rows) // 2
    begin = window.first - 1 - plan.warm
    order = list(islice(steps(cfg, count, begin), plan.warm + window.updates))
    if not window.draws:
        order = [undrawn(step) for step in order]
    needed = {step.view + count * step.mirrored for step in order}
    # With the longest one of all, for buffers on the GPU as large as those of the run.
    longest = max(range(count), key=lambda i: int(rows[i]["frames"]))
    chosen = sorted({step.view for step in order} | {longest})
    indices = [i + half for half in (0, count) for i in chosen]
    views = [data.view(rows[i]) for i in indices]

    frames = [row["frames"] for row in rows]
    runs = {kind: whole_run(cfg, frames, kind, plan.room) for kind in sources}
    heads: dict[str, list[DiskGrid]] = {}
    in_ram: dict[str, list[int]] = {}  # positions among ``indices``
    for kind, features in sources.items():
        files = [features.find(v.row, v.table).file for v in views]
        heads[kind] = each(lambda file: inspect(file, disk), files)
        held = runs[kind]["resident"] & needed
        in_ram[kind] = [i for i, index in enumerate(indices) if index in held]
    memory = budget(
        [sum(heads[kind][i].elements for i in in_ram[kind]) for kind in sources],
        1,
        sum(staging_bytes(run["buffer"], 0, BUFFERS) for run in runs.values()),
        job_memory()[0],
        BESIDE_THE_GRIDS,
    )

    prepared, filled = {}, {}
    for kind, features in sources.items():
        grids = [heads[kind][i] for i in in_ram[kind]]
        loading = Loading(sum(grid.nbytes for grid in grids))

        def fill(
            parts: list[Tensor],
            grids: list[DiskGrid] = grids,
            loading: Loading = loading,
        ) -> None:
            each(loading, grids, parts)

        start = time.monotonic()
        region, registered = resources.enter_context(
            share([grid.elements for grid in grids], fill, device)
        )
        seconds = time.monotonic() - start - registered
        examples = [
            view.example(grid.file, None if i in set(in_ram[kind]) else grid)
            for i, (view, grid) in enumerate(zip(views, heads[kind], strict=True))
        ]
        prepared[kind] = PreparedData(
            replace(dataset(data, features, examples, []), stats=stats),
            None,
            seconds,
            None,
            region=region,
            parent_register_seconds=registered,
            memory_plan=memory,
            staging_elements=runs[kind]["buffer"],
            staging_buffers=BUFFERS,
        )
        filled[kind] = dict(
            whole_run_grids=len(runs[kind]["resident"]),
            whole_run_bytes=runs[kind]["bytes"],
            buffer_bytes=2 * runs[kind]["buffer"],
            grids=len(grids),
            bytes=loading.done,
            seconds=seconds,
            mb_per_s=loading.done / 1e6 / seconds,
            register_seconds=registered,
        )
    place = {view: i for i, view in enumerate(chosen)}
    order = [step._replace(view=place[step.view]) for step in order]
    return prepared, order, dict(filled=filled, memory=memory, views=len(chosen))


def spread(values: Sequence[float]) -> Row:
    found = np.array(values, float)
    return dict(
        mean=float(found.mean()),
        p50=float(np.median(found)),
        p95=float(np.quantile(found, 0.95)),
        max=float(found.max()),
    )


def figures(rows: Sequence[Row]) -> Row:
    """Of the updates of one turn, or of a part of them."""
    decode = [row.get("decode_seconds", 0.0) for row in rows]
    whole_waits = [sum(row[key] for key in WAITS) for row in rows]
    waits = [all_ - own for all_, own in zip(whole_waits, decode, strict=True)]
    hits = ["disk_bytes" not in row for row in rows]
    whole = [row["feature_bytes"] for row in rows]
    found = sum(size for size, hit in zip(whole, hits, strict=True) if hit)
    return dict(
        updates=len(rows),
        seconds=spread([row["seconds"] for row in rows]),
        wait_seconds=spread(waits),  # without the decoding
        film_wait_seconds=spread([row["film_wait_seconds"] for row in rows]),
        late_updates=sum(wait > 0.1 for wait in waits),
        decode_seconds=spread(decode),
        compute_seconds=spread(
            [row["seconds"] - all_ for row, all_ in zip(rows, whole_waits, strict=True)]
        ),
        drawn_updates=sum(row["redrawn"] for row in rows),
        found_in_ram=dict(updates=sum(hits) / len(hits), bytes=found / sum(whole)),
        moved_mb_per_update=sum(whole) / 1e6 / len(rows),
        read_mb_per_update=(sum(whole) - found) / 1e6 / len(rows),
        copy_seconds=spread([row["transfer_seconds"] for row in rows]),
        grids=reading(rows),
    )


def decoding(data: Dataset, device: torch.device) -> Row:
    """Both schemes with nothing beside them, for a grid of a usual size."""
    held = [e.features for e in data.train if e.disk is None]
    grids = [grid for grid in held if isinstance(grid, Tensor)]
    mean = sum(grid.numel() for grid in grids) / len(grids)
    grid = min(grids, key=lambda grid: abs(grid.numel() - mean))
    found = lossy(grid, torch.ones(grid.shape[-1]), ["Q1", "Q2"], device)
    return dict(bytes=grid.nbytes, schemes=found)


def turns(
    plan: Plan,
    sets: dict[str, Dataset],
    order: Sequence[Step],
    advance: Callable[[Dataset, Sequence[Step]], Iterator[Row]],
    device: torch.device,
    ends: float,
) -> Iterator[tuple[Row, list[Row]]]:
    """The updates of a window with each kind in turns, and the rows of each time."""
    disk = disk_of(sets[BF16])
    for data in sets.values():
        for _ in advance(data, order[: plan.warm]):
            pass
    longest = 0.0
    for repeat in range(plan.repeats):
        # Neither kind always comes first.
        for kind in list(sets)[:: 1 if repeat % 2 == 0 else -1]:
            about: Row = dict(kind=kind, repeat=repeat)
            if time.time() + 1.1 * longest > ends:
                yield about | dict(left_out="no time"), []
                continue
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            begin, size, busy = time.monotonic(), disk.bytes, disk.busy_seconds()
            rows = list(advance(sets[kind], order[plan.warm :]))
            seconds = time.monotonic() - begin
            longest = max(longest, seconds)
            size, busy = disk.bytes - size, disk.busy_seconds() - busy
            about.update(
                wall_seconds=seconds,
                read_bytes=size,  # frames, too
                read_mb_per_s=size / 1e6 / busy if busy else None,
                peak_allocated=max(row.get("peak_allocated", 0) for row in rows),
                peak_reserved=max(row.get("peak_reserved", 0) for row in rows),
                all=figures(rows),
                steady=figures(rows[plan.filling :]),
            )
            yield about, rows


def run(
    output: Path,
    plan: Plan,
    window: Window,
    order: Sequence[Step],
    prepared: dict[str, PreparedData],
    ends: float,
) -> None:
    """The process of one window. What it has measured stays if a later turn fails."""
    from ..scripts.flow import gpu_device

    device, cfg = gpu_device(), load()
    with ExitStack() as stack:
        sets = {
            kind: stack.enter_context(part.worker(device))[0]
            for kind, part in prepared.items()
        }
        stack.enter_context(sdpa_kernel(BACKENDS))
        usage = stack.enter_context(watch(device))
        data = sets[BF16]
        if not (output / "decoding.json").exists():
            save_json(decoding(data, device), output / "decoding.json")
        disk = disk_of(data)
        parts = open_parts(data.identity, device, disk, visual=window.draws)
        learner = Learner(cfg, data, device, parts)
        film = parts.film([e.row for e in data.train[: len(data.train) // 2]])

        def advance(data: Dataset, part: Sequence[Step]) -> Iterator[Row]:
            # Numbers of its own, but the views and the draws of the run.
            done = learner.updater.done
            planned = [s._replace(done=done + i) for i, s in enumerate(part)]
            for (row,) in updates([learner], data, lambda: planned, film):
                yield {k: v for k, v in row.items() if k not in ("draws", "train")}

        found: list[Row] = []
        for about, rows in turns(plan, sets, order, advance, device, ends):
            with (output / ROWS).open("a") as file:
                for number, row in enumerate(rows, window.first):
                    row = dict(
                        window=window.name,
                        kind=about["kind"],
                        repeat=about["repeat"],
                        number=number,
                        **{k: v for k, v in row.items() if k != "step"},
                    )
                    print(json.dumps(row, allow_nan=False), file=file)
            found.append(about)
            print(json.dumps(about), flush=True)
            save_json(
                dict(
                    window=window._asdict(),
                    turns=found,
                    films=dict(film.totals),
                    memory=dict(usage),
                    process=process_memory(),
                    disk=disk.totals(),
                ),
                output / f"{window.name.replace(' ', '-')}.json",
            )


def main() -> None:
    from ..scripts.flow import gpu_device

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scheme", choices=("Q1", "Q2"), help="beside BF16")
    parser.add_argument("--trial", action="store_true")
    args = parser.parse_args()
    plan = TRIAL if args.trial else Plan()
    output = Path(os.environ["TENNIS_MEIJI_IA_OUTPUT_DIR"])
    device, cfg, ends = gpu_device(), load(), job_end() - SPARE_SECONDS
    disk = SharedDisk(plan.mb_per_s)
    # The network is that of the whole run, whichever views are timed.
    whole = Views(versions())
    whole.require_all()
    stats = whole.statistics([whole.view(row) for row in whole.training_rows()[0]])
    data = TrialViews(versions()) if args.trial else whole
    codes = None
    if args.trial:
        codes = output.parent / "trial-codes"
        trial_codes(data, cfg, args.scheme, codes, disk)
    # Before the grids are read: the codes are all there, and those of these grids.
    sources = {
        kind: open_grids(data, cfg.model_copy(update=dict(grids=kind)), codes)
        for kind in (BF16, args.scheme)
    }
    summary: Row = dict(
        commit=commit(),
        trial=args.trial,
        config=cfg.record(),
        features={kind: features.identity() for kind, features in sources.items()},
        windows={},
    )
    failed = []
    with ExitStack() as stack:
        stack.enter_context(guard(disk.progress, tell_stuck(disk)))
        for window in plan.windows:
            about: Row = window._asdict()
            summary["windows"][window.name] = about
            if time.time() + 60 * window.minutes > ends:
                about["left_out"] = "no time"
                continue
            start = time.monotonic()
            with ExitStack() as resources:
                prepared, order, info = prepare(
                    plan, window, sources, data, stats, cfg, disk, device, resources
                )
                about.update(info, prepared_seconds=time.monotonic() - start)
                print(json.dumps({window.name: about}), flush=True)
                code = spawn_and_join(run, output, plan, window, order, prepared, ends)
            about.update(returncode=code, seconds=time.monotonic() - start)
            if code:
                failed.append(window.name)
            save_json(summary, output / "summary.json")
    save_json(summary, output / "summary.json")
    if codes is not None:
        shutil.rmtree(codes)
    if failed:
        raise SystemExit(f"These windows broke down: {failed}")


if __name__ == "__main__":
    main()
