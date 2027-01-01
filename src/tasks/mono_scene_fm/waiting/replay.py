"""The simulation against the run of E035: the same updates, and the seconds of its log.

Only the rate of the shared disk is not in the log. Two are shown: the one at which the
run read before its first update, which is known without the waits, and the one at which
the simulation waits as long as the run did. The seconds of an update as a line over its
frames, and the costs of a byte and of a frame, are for ``plan``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.utils.io import save_json

from ..features.inputs import Row
from .order import Update, View, compare, read, updates
from .simulate import Need, Wait, fixed, simulate

Values: TypeAlias = NDArray[np.float64]

KNOWN_RATE = 128.0  # MB/s, of the 230 GB before the first update
LATE = 0.1  # seconds. More than the copies to the GPU take
UNPACK = 0.001  # seconds of a frame, see ``redraw.film``
WINDOW = 500


def line(frames: Values, seconds: Values) -> Row:
    """Least squares. Its mean over the same updates is that of ``seconds``."""
    slope, start = np.polyfit(frames, seconds, 1)
    left = seconds - start - slope * frames
    return dict(
        seconds=float(start),
        seconds_per_frame=float(slope),
        mean=float(seconds.mean()),
        updates=len(seconds),
        r2=float(1 - left.var() / seconds.var()),
    )


def spread(waits: Values) -> Row:
    return dict(
        mean=float(waits.mean()),
        p50=float(np.median(waits)),
        p95=float(np.quantile(waits, 0.95)),
        p99=float(np.quantile(waits, 0.99)),
        max=float(waits.max()),
        late=float((waits > LATE).mean()),
    )


def replay(
    views: Sequence[View],
    order: Sequence[Update],
    on_disk: Sequence[bool],
    compute: Sequence[float],
    costs: Row,
    rate: float,
) -> list[Wait]:
    needs = []
    for update, reads, seconds in zip(order, on_disk, compute, strict=True):
        view, draws = views[update.view], update.pictures > 0
        needs.append(
            Need(
                seconds,
                read=reads * view.feature_bytes / (1e6 * rate),
                beside=view.feature_bytes / 1e9 * costs["copy_seconds_per_gb"],
                film=draws * view.film_bytes / (1e6 * rate),
                unpack=draws * view.frames * costs["unpack_seconds_per_frame"],
                restore=draws * view.frames * costs["restore_seconds_per_frame"],
            )
        )
    return simulate(needs)


def beside(found: Sequence[Wait], logged: Values) -> Row:
    """What the simulation gives, and how well it finds the updates that waited."""
    both = np.array(found)
    waits, log = both.sum(1), logged.sum(1)
    sums = [
        w[: len(w) // WINDOW * WINDOW].reshape(-1, WINDOW).sum(1) for w in (waits, log)
    ]
    return dict(
        features=float(both[:, 0].mean()),
        film=float(both[:, 1].mean()),
        **spread(waits),
        correlation_of_updates=float(np.corrcoef(waits, log)[0, 1]),
        correlation_of_500_updates=float(np.corrcoef(*sums)[0, 1]),
    )


def main() -> None:
    from ..selfcorrect.config import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=Path, required=True, help="of ``order``")
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    views, order = read(args.order)
    lines = args.log.read_text().splitlines()
    found, drawn = updates(load(), len(views), len(order))
    if found != order or compare(views, order, drawn, lines) != len(order):
        raise ValueError(f"{args.log} is not the log of this order")
    rows = [json.loads(text) for text in lines]

    def column(key: str) -> Values:
        return np.array([row[key] for row in rows], float)

    logged = np.stack([column("prefetch_wait_seconds"), column("film_wait_seconds")], 1)
    frames, draws = column("frames"), np.array([u.pictures > 0 for u in order])
    compute = column("seconds") - logged.sum(1)
    on_disk = ["disk_bytes" in row for row in rows]
    resident = {
        u.view + len(views) * u.mirrored
        for u, reads in zip(order, on_disk, strict=True)
        if not reads
    }
    sizes = [view.feature_bytes for view in views] * 2
    room = sum(sizes[i] for i in resident)
    if fixed(sizes, room) != resident:
        raise ValueError("The run kept others in RAM than the largest ones")
    copy = column("transfer_seconds") / column("feature_bytes") * 1e9
    costs = dict(
        plain=line(frames[~draws], compute[~draws]),
        draws=line(frames[draws], compute[draws]),
        copy_seconds_per_gb=float(np.median(copy)),
        unpack_seconds_per_frame=UNPACK,
        # Most updates find their frames unpacked, and then this is all of the wait.
        restore_seconds_per_frame=float(np.median(logged[draws, 1] / frames[draws])),
    )

    def at(rate: float, seconds: Values = compute) -> Row:
        waits = replay(views, order, on_disk, seconds.tolist(), costs, rate)
        return dict(mb_per_s=rate, **beside(waits, logged))

    low, high, goal = 100.0, 150.0, logged.sum(1).mean()
    while high - low > 0.05:
        middle = (low + high) / 2
        low, high = (middle, high) if at(middle)["mean"] > goal else (low, middle)
    fitted = [costs["draws" if d else "plain"] for d in draws]
    lines_only = np.array([c["seconds"] for c in fitted]) + frames * np.array(
        [c["seconds_per_frame"] for c in fitted]
    )
    report = dict(
        resident_examples=len(resident),
        resident_bytes=room,
        read_mb_per_update=sum(
            sizes[u.view] for u, reads in zip(order, on_disk, strict=True) if reads
        )
        / 1e6
        / len(order),
        seconds_per_update=float(column("seconds").mean()),
        log=dict(
            features=float(logged[:, 0].mean()),
            film=float(logged[:, 1].mean()),
            **spread(logged.sum(1)),
        ),
        at_known_rate=at(KNOWN_RATE),
        at_rate_with_the_same_mean=at(round((low + high) / 2, 1)),
        at_known_rate_with_lines=at(KNOWN_RATE, lines_only),
        costs=costs,
    )
    save_json(report, args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
