"""Hours of the three stages of #5081 §3.4 for stored features of other sizes.

The order is that of E035. A stage is simulated by itself, so that its hours add up for
every choice. What is not known yet has several values: how much longer an update takes
with the rollout, and how many of the last updates draw. Validation, checkpoints and the
time between two jobs are left out for all methods alike.

``--decode`` and ``--beside`` add the seconds that a method takes for a GB of BF16: on the
GPU between two updates, or while the update before computes. Both are 0 unless given.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np

from src.utils.io import load_json, save_json

from ..features.inputs import Row
from .order import Update, View, read
from .replay import spread
from .simulate import Need, farthest, fixed, simulate

# The updates of a stage, from 0, without the last one.
STAGES = dict(fm=(0, 19_999), rollout=(19_999, 40_000), visual=(40_000, 50_000))
ROLLOUT = (1.0, 1.5, 2.0, 3.0)  # times the seconds of an update without it
DRAWS = (0.25, 0.5, 1.0)  # of the updates in the last stage
# For BF16 the first one holds exactly what the run of E035 held.
ROOMS = (229.52, 261.5, 290.0)  # GB
RATES = (100.0, 128.0, 150.0)  # MB/s
PLACES = ("fixed", "fixed, 32 ahead", "farthest")
SHOWN = ("fixed", 128.0)  # place and rate of ``stages.csv``
BITS = {
    "bf16": 16.0,
    "int8-g32": 8.5,
    "int8-g64": 8.25,
    "int8-outlier": 9.0,
    "int8-channel": 8.0,
    "int7-g32": 7.5,
    **{f"lossless-{share:.2f}": 16 * share for share in (0.50, 0.55, 0.60, 0.65)},
}


class Case(NamedTuple):
    method: str
    place: str
    room: float
    rate: float


class Extra(NamedTuple):
    """Seconds for a GB of BF16."""

    decode: float = 0.0
    beside: float = 0.0


def stages() -> Iterator[tuple[str, str, float, float]]:
    """Column, stage, and the two values that are not known."""
    yield "fm", "fm", 1.0, 0.0
    for times in ROLLOUT:
        yield f"rollout x{times:g}", "rollout", times, 0.0
    for times, share in product(ROLLOUT, DRAWS):
        yield f"visual x{times:g} {share:g}", "visual", times, share


def draws(update: int, share: float) -> bool:
    """Which updates of the last stage draw is not decided. Here, those of a smaller
    share are among those of a larger one, and every method has the same."""
    return random.Random(f"visual:{update}").random() < share


def line(cost: Row, frames: int) -> float:
    value: float = cost["seconds"] + cost["seconds_per_frame"] * frames
    return value


def stage(
    views: Sequence[View],
    order: Sequence[Update],
    sizes: Sequence[float],
    hits: Sequence[bool],
    costs: Row,
    rate: float,
    ahead: int,
    extra: Extra,
    times: float,
    share: float,
    first: int,
) -> tuple[Row, np.ndarray]:
    """``order`` and ``hits`` are those of the stage, and ``first`` is its first update.

    The rollout adds passes of the model to every update, also to those that draw.
    """
    needs, size, film = [], 0.0, 0.0
    for at, (update, hit) in enumerate(zip(order, hits, strict=True), first):
        view = views[update.view]
        compute = line(costs["plain"], view.frames)
        found = share > 0 and draws(at, share)
        more = (times - 1) * compute
        if found:
            compute = line(costs["draws"], view.frames)
        bytes_read = 0.0 if hit else sizes[update.view + len(views) * update.mirrored]
        whole = view.feature_bytes / 1e9
        size += bytes_read
        film += found * view.film_bytes
        needs.append(
            Need(
                compute + more + extra.decode * whole,
                read=bytes_read / (1e6 * rate),
                beside=extra.beside * whole,
                film=found * view.film_bytes / (1e6 * rate),
                unpack=found * view.frames * costs["unpack_seconds_per_frame"],
                restore=found * view.frames * costs["restore_seconds_per_frame"],
            )
        )
    waits = np.array(simulate(needs, ahead)).sum(1)
    compute = sum(need.compute for need in needs)
    row = dict(
        updates=len(needs),
        hours=(compute + waits.sum()) / 3600,
        compute_seconds=compute / len(needs),
        wait_seconds=spread(waits),
        feature_mb_per_update=size / 1e6 / len(needs),
        film_mb_per_update=film / 1e6 / len(needs),
        found_in_ram=dict(
            updates=sum(hits) / len(hits),
            bytes=1
            - size / sum(sizes[u.view + len(views) * u.mirrored] for u in order),
        ),
    )
    return row, waits


def place(
    case: Case, indices: Sequence[int], sizes: Sequence[float]
) -> tuple[float, list[bool], int]:
    """Bytes read before the first update, the updates served from RAM, and the buffers."""
    room, ahead = case.room * 1e9, 8
    if case.place == "farthest":
        begin, hits = farthest(indices, sizes, room)
        return sum(sizes[i] for i in begin), hits, ahead
    kept = fixed(sizes, room)
    if case.place != "fixed" and len(kept) < len(sizes):
        # The buffers hold the largest one on the disk, and 8 of them are paid for.
        ahead = 32
        largest = max(size for i, size in enumerate(sizes) if i not in kept)
        kept = fixed(sizes, room - (ahead - 8) * largest)
    return sum(sizes[i] for i in kept), [i in kept for i in indices], ahead


def run(
    views: Sequence[View],
    order: Sequence[Update],
    costs: Row,
    sizes: Mapping[str, Sequence[float]],
    extras: Mapping[str, Extra],
    case: Case,
) -> Row:
    own, count = sizes[case.method], len(views)
    filled, hits, ahead = place(case, [u.view + count * u.mirrored for u in order], own)
    row: Row = dict(
        **case._asdict(),
        stored_gb=sum(own) / 1e9,
        resident_gb=filled / 1e9,
        read_mb_per_update=sum(
            own[u.view + count * u.mirrored]
            for u, hit in zip(order, hits, strict=True)
            if not hit
        )
        / 1e6
        / len(order),
        fill_hours=filled / (3.6e9 * case.rate),
        # Everything is read once as it is now, and written once.
        convert_hours=0.0
        if case.method == "bf16"
        else (sum(own) + sum(sizes["bf16"])) / (3.6e9 * case.rate),
        stages={},
    )
    for name, key, times, share in stages():
        first, last = STAGES[key]
        row["stages"][name], _ = stage(
            views,
            order[first:last],
            own,
            hits[first:last],
            costs,
            case.rate,
            ahead,
            extras.get(case.method, Extra()),
            times,
            share,
            first,
        )
    return row


def total(
    row: Row, times: float, share: float, runs: int = 1, back: Row | None = None
) -> float:
    """Hours of one run, with its part of the conversion. ``back`` is the row of BF16 if
    the last stage reads that: it fills the RAM once more, with nothing beside it."""
    last = f"visual x{times:g} {share:g}"
    found = row["stages"]
    hours: float = row["convert_hours"] / runs + row["fill_hours"]
    hours += found["fm"]["hours"] + found[f"rollout x{times:g}"]["hours"]
    if back is None:
        return hours + float(found[last]["hours"])
    return hours + float(back["fill_hours"] + back["stages"][last]["hours"])


def write_tables(rows: Sequence[Row], directory: Path) -> None:
    """``hours.csv`` has the parts that ``total`` adds, for all cases. ``stages.csv`` says
    more about the stages of some."""
    parts = ["stored_gb", "resident_gb", "read_mb_per_update"]
    parts += ["fill_hours", "convert_hours"]
    names = [name for name, *_ in stages()]
    with (directory / "hours.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow([*Case._fields, *parts, *names])
        for row in rows:
            hours = [row["stages"][name]["hours"] for name in names]
            numbers = [f"{x:.3f}" for x in (*(row[part] for part in parts), *hours)]
            writer.writerow([*(row[key] for key in Case._fields), *numbers])
    waits = ("mean", "p50", "p95", "max")
    with (directory / "stages.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ["method", "room", "stage", "hours", "compute_seconds"]
            + [f"wait_{name}" for name in waits]
            + [
                "feature_mb_per_update",
                "film_mb_per_update",
                "hit_updates",
                "hit_bytes",
            ]
        )
        for row in rows:
            if (row["place"], row["rate"]) != SHOWN:
                continue
            for name, found in row["stages"].items():
                numbers = [
                    found["hours"],
                    found["compute_seconds"],
                    *(found["wait_seconds"][key] for key in waits),
                    found["feature_mb_per_update"],
                    found["film_mb_per_update"],
                    found["found_in_ram"]["updates"],
                    found["found_in_ram"]["bytes"],
                ]
                writer.writerow(
                    [row["method"], row["room"], name, *(f"{x:.3f}" for x in numbers)]
                )


def given_sizes(path: Path, views: Sequence[View]) -> list[float]:
    """Bytes of every file, as ``name,mirrored,bytes``: each view twice, and no other."""
    with path.open(newline="") as file:
        found = {
            (row["name"], bool(int(row["mirrored"]))): float(row["bytes"])
            for row in csv.DictReader(file)
        }
    wanted = [(view.name, mirrored) for mirrored in (False, True) for view in views]
    if set(found) != set(wanted):
        raise ValueError(f"{path}: not the {len(wanted)} files of the training")
    return [found[key] for key in wanted]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=Path, required=True, help="of ``order``")
    parser.add_argument("--replay", type=Path, required=True, help="of ``replay``")
    parser.add_argument(
        "--sizes", nargs=2, action="append", default=[], metavar=("METHOD", "CSV")
    )
    for name in Extra._fields:
        parser.add_argument(
            f"--{name}", nargs=2, action="append", default=[], metavar=("METHOD", "S")
        )
    parser.add_argument("--processes", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True, help="all of it, JSON")
    parser.add_argument("--tables", type=Path, required=True, help="their directory")
    args = parser.parse_args()
    views, order = read(args.order)
    whole = [float(view.feature_bytes) for view in views] * 2
    sizes = {name: [size * bits / 16 for size in whole] for name, bits in BITS.items()}
    sizes |= {name: given_sizes(Path(path), views) for name, path in args.sizes}
    extras: dict[str, Extra] = {}
    for field in Extra._fields:
        for name, seconds in getattr(args, field):
            if name not in sizes:
                raise ValueError(f"--{field}: no method {name}")
            extras[name] = extras.get(name, Extra())._replace(**{field: float(seconds)})
    cases = [Case(*case) for case in product(sizes, PLACES, ROOMS, RATES)]
    costs = load_json(args.replay)["costs"]
    with ProcessPoolExecutor(args.processes) as pool:
        rows = list(pool.map(partial(run, views, order, costs, sizes, extras), cases))
    save_json(
        dict(
            order=load_json(args.order / "order.json")["sha256"],
            costs=costs,
            extras={name: extra._asdict() for name, extra in extras.items()},
            rows=rows,
        ),
        args.output,
    )
    write_tables(rows, args.tables)


if __name__ == "__main__":
    main()
