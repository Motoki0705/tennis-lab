"""The updates of ``real`` beside the simulation, and the hours of a run that follow.

    python -m src.tasks.mono_scene_fm.waiting.results TIMING --conversion FILE \
        --order K --replay K/replay.json --output FILE

Every window is simulated twice. ``forecast`` is what ``windows`` would say of the same
updates before anything was measured. ``replayed`` has the seconds of every update and the
rate of the disk from the measurement, so that only the waits are left to compare.

The hours are those of ``plan`` with the measured rate, filling, conversion and decoding.
The line for the seconds of an update stays that of the 50,000 updates of E035, and the
ratio of the measured updates to it is in the report. ``hours_of_timing`` has the same
hours with a line through the measured updates, and ``references`` has them for other
rates of the disk and with more room for BF16 alone. ``heaviest`` is how much heavier
the network of a next run may be: how many times those seconds its own work may take, in
all stages and before what the rollout adds, until the codes save less than ``LINE``.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np

from src.utils.io import load_json, save_json

from ..compression.packed import Packed
from ..features.inputs import Row
from ..selfcorrect.config import Config, load
from ..training.disk import MB_PER_S
from ..training.features import elements
from .order import Update, View, read
from .plan import STAGES, Case, Extra, line, place, run, stage, total
from .real import BF16, ROOM, ROWS, WINDOWS, Window
from .replay import KNOWN_RATE, replay

# Of E036-D, in any of the kinds: what its training took beside the updates, which are
# the validations and the checkpoints, and the evaluation after it.
COMMON_HOURS = (110_708 - 50_000 * 2.131 + 1_958) / 3600
# The updates of a run for which a window stands. None of the windows has a rollout.
STANDS_FOR = {"fm usual": 40_000, "ft usual": 10_000}
# The rollout makes an update this much longer, and this share of the last ones draws.
CHOICES = dict(light=(1.0, 0.25), middle=(1.5, 0.5), heavy=(3.0, 1.0))
LINE = 0.05  # of the hours with BF16, which the codes have to save
MORE_ROOM = 290e9  # bytes, the most that ``plan`` has for the grids


def stored(view: View, cfg: Config, kind: str) -> int:
    """Bytes of its grid."""
    shape = tuple(cfg.features.shape(view.frames))
    size: int = 2 * elements(shape, None if kind == BF16 else Packed(kind, shape, ""))
    return size


def planned(
    views: Sequence[View], order: Sequence[Update], window: Window
) -> list[Update]:
    """Its updates, as ``real`` has made them."""
    part = order[window.first - 1 : window.first - 1 + window.updates]
    if len(part) != window.updates:
        raise ValueError(f"{window.name}: beyond the order")
    return list(part) if window.draws else [u._replace(pictures=0) for u in part]


def same(views: Sequence[View], part: Sequence[Update], rows: Sequence[Row]) -> None:
    """The measured updates have to be those of the order."""
    wanted = [(views[u.view].name, u.mirrored, u.pictures > 0) for u in part]
    if wanted != [(r["name"], r["flipped"], r["redrawn"]) for r in rows]:
        raise ValueError("The updates are not those of the order")


def simulated(
    views: Sequence[View],
    part: Sequence[Update],
    on_disk: Sequence[bool],
    compute: Sequence[float],
    costs: Row,
    rate: float,
) -> Row:
    waits = np.array(replay(views, part, on_disk, compute, costs, rate))
    return dict(
        mb_per_s=rate,
        seconds=float(np.mean(compute) + waits.sum(1).mean()),
        wait_seconds=float(waits.sum(1).mean()),
        film_wait_seconds=float(waits[:, 1].mean()),
    )


def per_update(turns: Sequence[Sequence[Row]], key: str) -> list[float]:
    """The median over the turns, for every update of the window."""
    return [
        median(row.get(key, 0.0) for row in rows) for rows in zip(*turns, strict=True)
    ]


def window_report(
    window: Window,
    found: Row,
    rows: dict[str, list[list[Row]]],
    views: Sequence[View],
    order: Sequence[Update],
    costs: Row,
    cfg: Config,
) -> Row:
    part, report = planned(views, order, window), dict[str, Row]()
    for kind, turns in rows.items():
        for turn in turns:
            same(views, part, turn)
        own = [view._replace(feature_bytes=stored(view, cfg, kind)) for view in views]
        on_disk = ["disk_bytes" in row for row in turns[0]]
        about = [t for t in found["turns"] if t["kind"] == kind and "all" in t]
        seconds, waits = (
            per_update(turns, key) for key in ("seconds", "prefetch_wait_seconds")
        )
        films, decode = (
            per_update(turns, key) for key in ("film_wait_seconds", "decode_seconds")
        )
        # The wait of a row has the decoding in it, and the simulation counts it as work.
        busy = [
            s - w - f + d
            for s, w, f, d in zip(seconds, waits, films, decode, strict=True)
        ]
        by_line = [
            line(costs["draws" if u.pictures else "plain"], views[u.view].frames)
            for u in part
        ]
        rates = [turn["read_mb_per_s"] for turn in about]
        report[kind] = dict(
            turns=[
                dict(
                    repeat=turn["repeat"],
                    read_mb_per_s=turn["read_mb_per_s"],
                    **{
                        f"{where}_{key}": turn[where][key]["mean"]
                        for where in ("all", "steady")
                        for key in (
                            "seconds",
                            "wait_seconds",
                            "decode_seconds",
                            "compute_seconds",
                        )
                    },
                )
                for turn in about
            ],
            seconds=float(np.mean(seconds)),
            compute_seconds=float(np.mean(busy) - np.mean(decode)),
            decode_seconds=float(np.mean(decode)),
            compute_by_line=float(np.mean(by_line)),
            forecast=simulated(own, part, on_disk, by_line, costs, KNOWN_RATE),
            replayed=simulated(own, part, on_disk, busy, costs, median(rates)),
        )
    return report


def through(rows: Sequence[Row], costs: Row) -> Row:
    """``costs`` with lines through these updates, of both kinds and all turns."""
    found = dict(costs)
    for key, drawn in (("plain", False), ("draws", True)):
        part = [row for row in rows if row["redrawn"] == drawn]
        seconds = [
            row["seconds"] - row["prefetch_wait_seconds"] - row["film_wait_seconds"]
            for row in part
        ]
        slope, start = np.polyfit([row["frames"] for row in part], seconds, 1)
        found[key] = dict(
            seconds=float(start), seconds_per_frame=float(slope), updates=len(part)
        )
    return found


def decode_seconds_per_gb(rows: Sequence[Row], sizes: dict[str, int]) -> float:
    """Of BF16, over all measured updates from codes. ``sizes`` are those of the grids."""
    seconds = sum(row["decode_seconds"] for row in rows)
    return 1e9 * float(seconds) / sum(sizes[row["name"]] for row in rows)


def spread_hours(windows: Row) -> float | None:
    """How far the turns are apart, the kind for which it is more, as if all updates of a
    run were. None if a window is missing."""
    if not STANDS_FOR.keys() <= windows.keys():
        return None
    found = 0.0
    for name, updates in STANDS_FOR.items():
        apart = []
        for kind in windows[name].values():
            seconds = [turn["all_seconds"] for turn in kind["turns"]]
            apart.append(max(seconds) - min(seconds))
        found += updates * max(apart) / 3600
    return found


def heavier(
    views: Sequence[View],
    order: Sequence[Update],
    costs: Row,
    sizes: Sequence[float],
    extra: Extra,
    case: Case,
    times: float,
    share: float,
) -> Callable[[float], float]:
    """Hours as ``total`` has them, without the conversion, if the work of the network
    takes so many times as long. Drawing does not."""
    count = len(views)
    filled, hits, ahead = place(
        case, [u.view + count * u.mirrored for u in order], sizes
    )
    parts = (("fm", 1.0, 0.0), ("rollout", times, 0.0), ("visual", times, share))

    def whole(factor: float) -> float:
        found: float = filled / (3.6e9 * case.rate)
        for name, more, drawn in parts:
            first, last = STAGES[name]
            row, _ = stage(
                views,
                order[first:last],
                sizes,
                hits[first:last],
                costs,
                case.rate,
                ahead,
                extra,
                factor * more,
                drawn,
                first,
            )
            found += row["hours"]
        return found

    return whole


def largest(saved: Callable[[float], float], most: float = 64.0) -> float | None:
    """The factor, to 0.01, from which on ``saved`` is less than ``LINE``. None if it is
    so without any. The waits that are saved only become shorter with more work."""
    low, high = 1.0, most
    if saved(low) < LINE:
        return None
    if saved(high) >= LINE:
        raise ValueError(f"The codes save enough with {most} times the work, too")
    while high - low > 0.01:
        middle = (low + high) / 2
        low, high = (middle, high) if saved(middle) >= LINE else (low, middle)
    return low


def hours(
    views: Sequence[View],
    order: Sequence[Update],
    costs: Row,
    cfg: Config,
    scheme: str,
    decode: float,
    rate: float,
    conversion: Row,
    room: float = ROOM,
) -> Row:
    """Of 50,000 updates, with the whole conversion in one run. ``room`` is that of BF16:
    the codes always have ``ROOM``."""
    sizes = {
        kind: [float(stored(view, cfg, kind)) for view in views] * 2
        for kind in (BF16, scheme)
    }
    # ``plan`` has its own name for the grids as they are now.
    sizes["bf16"] = sizes.pop(BF16)
    extras = {scheme: Extra(decode=decode)}
    cases = {
        kind: Case(kind, "fixed", (room if kind == "bf16" else ROOM) / 1e9, rate)
        for kind in sizes
    }
    rows = {
        kind: run(views, order, costs, sizes, extras, case)
        for kind, case in cases.items()
    }
    rows[scheme]["convert_hours"] = conversion["written"]["wall_seconds"] / 3600
    found: Row = dict(
        common_hours=COMMON_HOURS,
        mb_per_s=rate,
        decode_seconds_per_gb=decode,
        fill_hours={kind: row["fill_hours"] for kind, row in rows.items()},
        convert_hours=rows[scheme]["convert_hours"],
    )
    for name, (times, share) in CHOICES.items():
        old, new = (
            heavier(
                views,
                order,
                costs,
                sizes[kind],
                extras.get(kind, Extra()),
                cases[kind],
                times,
                share,
            )
            for kind in ("bf16", scheme)
        )

        def saved(
            factor: float,
            old: Callable[[float], float] = old,
            new: Callable[[float], float] = new,
        ) -> float:
            convert: float = found["convert_hours"]
            return 1 - (COMMON_HOURS + convert + new(factor)) / (
                COMMON_HOURS + old(factor)
            )

        before = COMMON_HOURS + total(rows["bf16"], times, share)
        ways = dict(
            codes=COMMON_HOURS + total(rows[scheme], times, share),
            codes_then_bf16=COMMON_HOURS
            + total(rows[scheme], times, share, back=rows["bf16"]),
        )
        found[name] = dict(
            bf16=before,
            **ways,
            saved={way: 1 - after / before for way, after in ways.items()},
            last_stage={
                kind: row["stages"][f"visual x{times:g} {share:g}"]["hours"]
                for kind, row in rows.items()
            },
            heaviest=largest(saved),
        )
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timing", type=Path, help="the outputs of ``real``")
    parser.add_argument("--conversion", type=Path, required=True)
    parser.add_argument("--order", type=Path, required=True, help="of ``order``")
    parser.add_argument("--replay", type=Path, required=True, help="of ``replay``")
    parser.add_argument("--processes", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    views, order = read(args.order)
    costs, cfg = load_json(args.replay)["costs"], load()
    summary, conversion = (
        load_json(args.timing / "summary.json"),
        load_json(args.conversion),
    )
    (scheme,) = set(summary["features"]) - {BF16}
    if (
        conversion["manifest_sha256"]
        != (summary["features"][scheme]["packed"]["manifest_sha256"])
    ):
        raise ValueError("The timing has read another conversion")
    rows: dict[str, dict[str, dict[int, list[Row]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for text in (args.timing / ROWS).read_text().splitlines():
        row = json.loads(text)
        rows[row["window"]][row["kind"]][row["repeat"]].append(row)
    report: Row = dict(scheme=scheme, windows={})
    for window in WINDOWS:
        if window.name in rows:
            report["windows"][window.name] = window_report(
                window,
                load_json(args.timing / f"{window.name.replace(' ', '-')}.json"),
                {kind: [*turns.values()] for kind, turns in rows[window.name].items()},
                views,
                order,
                costs,
                cfg,
            )
    coded = [r for w in rows.values() for turn in w[scheme].values() for r in turn]
    rates = [
        turn["read_mb_per_s"]
        for w in report["windows"].values()
        for turn in w[BF16]["turns"]
    ]
    rate = median(rates)
    decode = decode_seconds_per_gb(coded, {v.name: v.feature_bytes for v in views})
    everything = [
        row
        for w in rows.values()
        for turns in w.values()
        for turn in turns.values()
        for row in turn
    ]
    own = through(everything, costs)
    ways = [(costs, rate, ROOM), (own, rate, ROOM)]
    ways += [(costs, min(rates), ROOM), (costs, MB_PER_S, ROOM)]
    ways += [(costs, rate, MORE_ROOM), (costs, MB_PER_S, MORE_ROOM)]
    with ProcessPoolExecutor(args.processes) as pool:
        made = [
            pool.submit(
                hours, views, order, lines, cfg, scheme, decode, speed, conversion, room
            )
            for lines, speed, room in ways
        ]
        report["hours"], report["hours_of_timing"], *others = (
            one.result() for one in made
        )
    report["references"] = [
        dict(mb_per_s=speed, room_of_bf16=room, hours=found)
        for (_, speed, room), found in zip(ways[2:], others, strict=True)
    ]
    report["lines_of_timing"] = {key: own[key] for key in ("plain", "draws")}
    report["spread_hours"] = spread_hours(report["windows"])
    save_json(report, args.output)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
