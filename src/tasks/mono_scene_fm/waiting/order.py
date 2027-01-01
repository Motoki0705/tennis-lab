"""The order of the updates, made again from the sampler and held against the logs.

What a log does not reach is only made again. The record says for which updates a log
agrees, and for none that it "should". One difference ends the check.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections.abc import Iterable, Sequence
from hashlib import sha256
from itertools import islice
from math import prod
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import load_json, save_json

from ..allmatch.data import AllMatch
from ..allmatch.inputs import AllMatchInputs
from ..features.inputs import Row
from ..selfcorrect.config import CONDITIONS, NAME, Config, load
from ..selfcorrect.order import steps

ORDER, VIEWS = "order.csv.gz", "views.csv"


class View(NamedTuple):
    """One view. Its mirrored features have the same size."""

    name: str
    frames: int
    feature_bytes: int  # as they are stored now, in BF16
    film_bytes: int  # the original frames, needed only to draw


class Update(NamedTuple):
    view: int
    mirrored: bool
    pictures: int  # of its four states, those that are drawn


def views(cfg: Config, rows: Iterable[Row], films: Path) -> list[View]:
    """``rows`` are the training rows, and ``films`` the manifest of the frames."""
    sizes = {
        f"{row['clip']}-{row['camera']}": sum(row["sizes"])
        for row in load_json(films)["examples"]
    }
    found = []
    for row in rows:
        name, frames = f"{row['clip']}-{row['camera']}", row["frames"]
        size = prod(cfg.features.shape(frames)) * torch.bfloat16.itemsize
        found.append(View(name, frames, size, sizes[name]))
    return found


def updates(cfg: Config, count: int, total: int) -> tuple[list[Update], list[Row]]:
    """The first ``total`` updates of ``count`` views, and their draws as a log has them."""
    found, drawn = [], []
    for step in islice(steps(cfg, count), total):
        pictures = sum(draw.kind == "redrawn" for draw in step.draws)
        found.append(Update(step.view, step.mirrored, pictures))
        # The run keeps the times in single precision.
        draws = [dict(s=float(np.float32(d.s)), kind=d.kind) for d in step.draws]
        drawn.append(dict(draws=draws, redrawn=step.redrawn))
    return found, drawn


def compare(
    views: Sequence[View],
    order: Sequence[Update],
    drawn: Sequence[Row],
    log: Iterable[str],
) -> int:
    """How many updates the log has. The first one that differs is named in the error."""
    last = 0
    for last, line in enumerate(log, 1):
        row = json.loads(line)
        if last > len(order):
            raise ValueError(f"The log has more than {len(order)} updates")
        (at, mirrored, _), view = order[last - 1], views[order[last - 1].view]
        expected = dict(
            step=last,
            name=view.name,
            flipped=mirrored,
            frames=view.frames,
            feature_bytes=view.feature_bytes,
            **drawn[last - 1],
        )
        found = {key: row[key] for key in expected}
        found["draws"] = [d | dict(s=float(np.float32(d["s"]))) for d in found["draws"]]
        if wrong := [key for key in expected if found[key] != expected[key]]:
            raise ValueError(f"Update {last}, view {at}: the log has another {wrong}")
    return last


def write(views: Sequence[View], order: Sequence[Update], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / VIEWS).open("w", newline="") as file:
        csv.writer(file, lineterminator="\n").writerows([View._fields, *views])
    lines = [",".join(Update._fields), *(f"{v},{m:d},{p}" for v, m, p in order)]
    # Without a name and a time, the same order always gives the same file.
    data = gzip.compress("\n".join([*lines, ""]).encode(), 9, mtime=0)
    (directory / ORDER).write_bytes(data)


def read(directory: Path) -> tuple[list[View], list[Update]]:
    with (directory / VIEWS).open(newline="") as file:
        rows = list(csv.reader(file))
    if tuple(rows[0]) != View._fields:
        raise ValueError(f"{directory / VIEWS}: other columns")
    lines = gzip.decompress((directory / ORDER).read_bytes()).decode().splitlines()
    if lines[0] != ",".join(Update._fields):
        raise ValueError(f"{directory / ORDER}: other columns")
    order = [tuple(map(int, line.split(","))) for line in lines[1:]]
    return (
        [View(name, *map(int, sizes)) for name, *sizes in rows[1:]],
        [Update(view, bool(mirrored), pictures) for view, mirrored, pictures in order],
    )


def digest(directory: Path) -> Row:
    """Of the two files, and of the order as text: a gzip file may differ between
    versions of zlib though the order is the same."""
    text = gzip.decompress((directory / ORDER).read_bytes())
    return {
        VIEWS: file_sha256(directory / VIEWS),
        ORDER: file_sha256(directory / ORDER),
        f"{ORDER}, unpacked": sha256(text).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--films", type=Path, required=True, help="their manifest.json")
    parser.add_argument(
        "--log", nargs=2, action="append", required=True, metavar=("CONDITION", "FILE")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cfg = load(CONDITIONS[NAME])
    rows, _ = AllMatch(args.videos, AllMatchInputs(args.inputs)).training_rows()
    found = views(cfg, rows, args.films)
    order, drawn = updates(cfg, len(found), cfg.total)
    logs = []
    for name, path in args.log:
        own = load(CONDITIONS[name])
        if updates(own, len(found), own.total) != (order, drawn):
            raise ValueError(f"{name} has another order than {cfg.name}")
        with Path(path).open() as log:
            agrees = compare(found, order, drawn, log)
        logs.append(
            dict(
                condition=name,
                seed=own.seed,
                log_sha256=file_sha256(Path(path)),
                log_agrees_with_updates=[1, agrees],
                only_made_again=[agrees + 1, own.total] if agrees < own.total else None,
            )
        )
    write(found, order, args.output)
    once = sum(view.feature_bytes for view in found)
    report = dict(
        updates=len(order),
        views=len(found),
        with_mirrored=2 * len(found),
        bytes_of_all_features=2 * once,
        bytes_of_all_updates=sum(found[u.view].feature_bytes for u in order),
        updates_that_draw=sum(u.pictures > 0 for u in order),
        compared=["step", "name", "flipped", "frames", "feature_bytes", "draws"],
        logs=logs,
        sha256=digest(args.output),
    )
    save_json(report, args.output / "order.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
