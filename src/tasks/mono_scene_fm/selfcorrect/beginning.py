"""How a training of E036 begins, beside the one of E035.

E036.md registered what is looked at after 1,000 and 3,000 updates, and from which values
on the training is stopped. Nothing is stopped here: a person reads this and decides.

Both trainings take the same view with the same draws at every update, so their losses are
compared update by update. All losses are those of the first prediction, which every draw
has. Of another healthy training, the same ratios show how far two of them differ. They
change no limit.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import median
from typing import NamedTuple

from src.utils.io import load_json, save_json

from ..features.inputs import Row
from .config import CONDITIONS, NAME, load
from .weights import NEEDS

LOOKS = (1_000, 3_000)  # after so many updates
WINDOW = 100  # updates before that, of which the median counts
HEADS = ("heatmap", "tte", "hitter")


class Rule(NamedTuple):
    expected: tuple[float, float]  # what is outside is recorded, and the run goes on
    stop: Mapping[int, float]  # by look: from this value on


RULES = {
    # Of what the untrained heads lose in the same view.
    **{name: Rule((0.0, 0.9), {1_000: 1.5, 3_000: 1.0}) for name in HEADS},
    # All that D or E adds, of the losses that E035 has.
    "added": Rule((0.0, 0.15), {1_000: 1.0, 3_000: 1.0}),
    # These losses, of those of E035 at the same update.
    "base": Rule((0.9, 1.1), {3_000: 1.5}),
    # The norm before the clip, of that of E035.
    "norm": Rule((0.5, 2.0), {}),
}
# E035 was clipped at each of its first 3,000 updates, so a large norm alone says little.
# It counts together with ``base``, at both looks.
NORM_AND_BASE = (4.0, 1.5)


def read_log(path: Path) -> list[Row]:
    """The updates from the first one on. A line that is still being written is not one."""
    text = path.read_text()
    rows = [json.loads(line) for line in text[: text.rfind("\n") + 1].splitlines()]
    if [r["step"] for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError(f"{path}: not every update from the first one on")
    return rows


def require_same_updates(found: Sequence[Row], other: Sequence[Row]) -> None:
    def of(row: Row) -> tuple[object, ...]:
        return row["name"], row["flipped"], [d["s"] for d in row["draws"]]

    for a, b in zip(found, other, strict=False):
        if of(a) != of(b):
            raise ValueError(f"Update {a['step']}: another view or other draws")


def added(row: Row) -> float:
    train: dict[str, float] = row["train"]
    return sum(v for k, v in train.items() if k.startswith("first/weighted_"))


def base(row: Row) -> float:
    total: float = row["train"]["first/total"]
    return total - added(row)


def beside(rows: Sequence[Row], first: Sequence[Row]) -> dict[str, float]:
    """The ratios to E035 over the same updates."""

    def norm(rows: Sequence[Row]) -> float:
        return float(median(r["grad_norm_before_clip"] for r in rows))

    pairs = zip(rows, first, strict=True)
    return dict(
        base=median(base(a) / base(b) for a, b in pairs), norm=norm(rows) / norm(first)
    )


def contacts(rows: Sequence[Row], untrained: Mapping[str, Row]) -> dict[str, float]:
    """``untrained`` has the terms of every view in the report of ``start.py``. A mirrored
    view has the same contacts, and with them the same losses there."""
    found = {}
    for name in HEADS:
        ratios = [
            r["train"][f"first/{name}"] / untrained[r["name"]][name]
            for r in rows
            if any(r["targets"][k] > 0 for k in NEEDS[name])
        ]
        found[name] = median(ratios)
    return found | dict(added=median(added(r) / base(r) for r in rows))


def judged(values: Mapping[str, float], look: int) -> dict[str, Row]:
    found = {}
    for name, value in values.items():
        rule = RULES[name]
        least, most = rule.expected
        state = "expected" if least <= value <= most else "recorded"
        if value >= rule.stop.get(look, float("inf")):
            state = "STOP"
        found[name] = dict(value=value, state=state)
    if all(
        values[k] >= x for k, x in zip(("norm", "base"), NORM_AND_BASE, strict=True)
    ):
        found["norm"]["state"] = found["base"]["state"] = "STOP"
    return found


def compare(
    run: Sequence[Row],
    first: Sequence[Row],
    others: Mapping[str, Sequence[Row]],
    untrained: Mapping[str, Row] | None,
) -> list[Row]:
    """One row for each look that ``run`` has come to."""
    for rows in (run, *others.values()):
        require_same_updates(rows, first)
    found = []
    for look in LOOKS:
        part = slice(look - WINDOW, look)
        if len(run) < look:
            continue
        if len(first) < look:
            raise ValueError(f"The log of {NAME} ends before update {look}")
        values = beside(run[part], first[part])
        if untrained is not None:
            values = contacts(run[part], untrained) | values
        found.append(
            dict(
                update=look,
                values=judged(values, look),
                others={
                    name: beside(rows[part], first[part])
                    for name, rows in others.items()
                    if len(rows) >= look
                },
            )
        )
    return found


def as_text(name: str, updates: int, found: Sequence[Row]) -> str:
    lines = [f"{name}, {updates} updates in the log"]
    for row in found:
        look = row["update"]
        lines += [
            "",
            f"Update {look}, medians of {WINDOW} updates",
            "",
            f"| of {name} | value | expected | stop from | |",
            "|---|---|---|---|---|",
        ]
        for key, value in row["values"].items():
            least, most = RULES[key].expected
            stop = RULES[key].stop.get(look)
            if key == "norm":
                limits = "{} with base {}".format(*NORM_AND_BASE)
            else:
                limits = "–" if stop is None else f"{stop:g}"
            lines.append(
                f"| {key} | {value['value']:.3g} | {least:g}–{most:g} | {limits} "
                f"| {value['state']} |"
            )
        for other, ratios in row["others"].items():
            text = ", ".join(f"{k} {v:.3g}" for k, v in ratios.items())
            lines.append(f"\nFor the record, {other} beside {NAME}: {text}")
        stops = [k for k, v in row["values"].items() if v["state"] == "STOP"]
        lines.append(
            f"\nA CONDITION TO STOP IS MET: {', '.join(stops)}. Nothing has stopped the "
            "run. E036.md: stop it by hand, change no weight, and ask."
            if stops
            else "\nNo condition to stop is met."
        )
    if missing := [str(x) for x in LOOKS if updates < x]:
        lines += ["", f"Not there yet: update {', '.join(missing)}"]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "logs", nargs="+", metavar="CONDITION=LOG", help="the training, and any others"
    )
    parser.add_argument("--first", type=Path, required=True, help="the log of E035")
    parser.add_argument("--start", type=Path, help="of start.py, for D and E")
    parser.add_argument("--output", type=Path, help="the same as JSON")
    args = parser.parse_args()
    pairs = [text.partition("=")[::2] for text in args.logs]
    if unknown := [name for name, _ in pairs if name not in CONDITIONS]:
        parser.error(f"expected {', '.join(CONDITIONS)}, not {', '.join(unknown)}")
    (name, log), *others = pairs
    events, untrained = load(CONDITIONS[name]).events, None
    if events is not None:
        if args.start is None:
            parser.error(f"{name} needs --start")
        report = load_json(args.start)
        if report["events_sha256"] != events.table_sha256:
            raise ValueError(f"{args.start}: of other contacts than the settings")
        untrained = {row["name"]: row["terms"] for row in report["rows"]}
    run = read_log(Path(log))
    if any(("targets" in row) != (events is not None) for row in run):
        raise ValueError(f"{log}: not the log of {name}")
    found = compare(
        run,
        read_log(args.first),
        {other: read_log(Path(path)) for other, path in others},
        untrained,
    )
    if args.output is not None:
        save_json(dict(run=name, updates=len(run), looks=found), args.output)
    print(as_text(name, len(run), found))


if __name__ == "__main__":
    main()
