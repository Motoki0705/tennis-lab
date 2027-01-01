"""Which 500 updates in a row are worth timing on the real GPU, for every stage.

- ``longest wait``: where BF16 waits most, of all the places a window can have.
- ``most read``: where INT8 reads most from the shared disk. It hardly waits anywhere.
- ``most bytes``: where the features of the updates are largest, in RAM or not. Copies and
  decoding take longest there.
- ``usual``: whose updates are nearest to the mean of the stage in the bytes of their
  features, in what either method reads, and in how long BF16 waits.

Every window is also simulated by itself, with empty buffers at its start, as a timing
would run it. ``resident_gb`` is what such a timing needs in RAM before it starts.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.utils.io import load_json, save_json

from ..features.inputs import Row
from .order import Update, View, read
from .plan import BITS, STAGES, Case, Extra, place, stage
from .replay import WINDOW, Values

METHODS = ("bf16", "int8-g32")
ROOM, RATE = 229.52, 128.0
TIMES, SHARE = 1.5, 0.5  # of the values that are not known, one in the middle
LONG = 800  # frames


def sums(values: Values, window: int = WINDOW) -> Values:
    """Of every ``window`` values in a row."""
    whole = np.concatenate(([0.0], np.cumsum(values)))
    found: Values = whole[window:] - whole[:-window]
    return found


def usual(columns: Sequence[Values], window: int = WINDOW) -> int:
    """The start of the window whose means are nearest to those of all, each of them in
    units of how much it differs between windows."""
    far = np.zeros(len(columns[0]) - window + 1)
    for column in columns:
        means = sums(column, window) / window
        if (spread := means.std()) > 0:
            far += ((means - column.mean()) / spread) ** 2
    return int(far.argmin())


def windows(views: Sequence[View], order: Sequence[Update], costs: Row) -> Row:
    frames = np.array([views[u.view].frames for u in order], float)
    size = np.array([views[u.view].feature_bytes for u in order], float)
    indices = [u.view + len(views) * u.mirrored for u in order]
    stored, hits = {}, {}
    for name in METHODS:
        stored[name] = [view.feature_bytes * BITS[name] / 16 for view in views] * 2
        _, hits[name], _ = place(Case(name, "fixed", ROOM, RATE), indices, stored[name])
    reads = {
        name: np.array(
            [
                stored[name][i] * (not hit)
                for i, hit in zip(indices, hits[name], strict=True)
            ]
        )
        for name in METHODS
    }

    def timed(name: str, key: str, first: int, last: int) -> tuple[Row, Values]:
        times = 1.0 if key == "fm" else TIMES
        share = SHARE if key == "visual" else 0.0
        part = slice(first, last)
        return stage(
            views, order[part], stored[name], hits[name][part], costs, RATE, 8, Extra(),
            times, share, first,
        )  # fmt: skip

    report: Row = {}
    for key, (first, last) in STAGES.items():
        part = slice(first, last)
        waits = {name: timed(name, key, first, last)[1] for name in METHODS}
        starts = {
            "longest wait, bf16": int(sums(waits["bf16"]).argmax()),
            "most read, int8-g32": int(sums(reads["int8-g32"][part]).argmax()),
            "most bytes": int(sums(size[part]).argmax()),
            "usual": usual(
                [size[part], *(reads[name][part] for name in METHODS), waits["bf16"]]
            ),
        }
        report[key] = {}
        for what, start in starts.items():
            begin, end = first + start, first + start + WINDOW
            inside = slice(begin, end)
            row: Row = dict(
                updates=[begin + 1, end],
                mean_frames=float(frames[inside].mean()),
                long_updates=int((frames[inside] >= LONG).sum()),
                feature_mb_per_update=float(size[inside].mean() / 1e6),
            )
            for name in METHODS:
                alone, _ = timed(name, key, begin, end)
                kept = {
                    i
                    for i, hit in zip(indices[inside], hits[name][inside], strict=True)
                    if hit
                }
                row[name] = dict(
                    resident_gb=sum(stored[name][i] for i in kept) / 1e9,
                    read_mb_per_update=float(reads[name][inside].mean() / 1e6),
                    wait_seconds=float(waits[name][start : start + WINDOW].mean()),
                    alone=dict(
                        seconds_per_update=alone["hours"] * 3600 / WINDOW,
                        wait_seconds=alone["wait_seconds"]["mean"],
                    ),
                )
            report[key][what] = row
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=Path, required=True, help="of ``order``")
    parser.add_argument("--replay", type=Path, required=True, help="of ``replay``")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    found = windows(*read(args.order), load_json(args.replay)["costs"])
    save_json(
        dict(room_gb=ROOM, mb_per_s=RATE, rollout=TIMES, draws=SHARE, windows=found),
        args.output,
    )


if __name__ == "__main__":
    main()
