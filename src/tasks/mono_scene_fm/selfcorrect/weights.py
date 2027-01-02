"""The rule that gives the weights of the losses of the contacts and of the flights.

E036.md registered it before the first measurement. The floor alone got another rule after
that measurement, and before any training of D or E. Its weight had come out at the limit
of 10, which has nothing behind it: the ball of a trained network is hardly ever below the
floor, which says nothing about the start. Now the loss of a fresh network, see
``start.py``, and the ratio early in the training limit it too.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from statistics import median

import numpy as np

from src.utils.io import load_json, save_json

from ..features.inputs import Row

# These count ``s`` in the objective, see ``objective.contact_terms``.
LATE = (
    *("reach", "reach_by_ball", "reach_by_player"),
    *("velocity", "dynamics", "bounce", "contact", "floor"),
)
# A loss without any of these targets is zero, and no view of its row in the table.
NEEDS = dict(
    heatmap=("heat_times",),
    tte=("tte_times",),
    hitter=("hitters", "hitter_sides"),
    reach=("reaches",),
    velocity=("moves",),
    dynamics=("bends",),
    bounce=("bounces_from_both_sides",),
    contact=("contacts",),
    floor=("play_times",),
)

# The rule for the weights. The losses of a group share this ratio to the gradient of the
# losses of E035 equally, and none has more than ``MOST`` where it is active.
GROUPS = (
    ("heatmap", "tte", "hitter", "reach"),
    ("velocity", "dynamics", "bounce", "contact", "floor"),
)
SHARE, MOST = 0.2, 0.3
FEWEST = 0.05  # of the rows. With less of them, their largest ratio alone counts
# No weight is larger, however small the ratio is. A run begins with fresh heads, which
# lose about 1 in each of these, and here they have learned: what they get right pulls at
# nothing. The other limit has no statistics behind it.
LIMITS = {name: 2.0 if name in ("heatmap", "tte", "hitter") else 10.0 for name in NEEDS}
STEP = 25_000  # of the checkpoint, registered with the rule
EARLY = 5_000  # the checkpoint for the floor
AT_START = 2.0  # how much the floor may add to the loss of a fresh network


def ratio(row: Row, name: str) -> float:
    """The gradient of a loss as it counts, over that of the losses of E035."""
    norm: float = row["terms"][name]["norm"] / row["e035"]["norm"]
    return norm * (row["s"] if name in LATE else 1.0)


def share_out(
    rows: Sequence[Row],
    groups: Sequence[Sequence[str]],
    limits: Mapping[str, float],
    ratio: Callable[[Row, str], float],
) -> dict[str, Row]:
    """A loss is active in a row if it has targets there and its gradient is not zero.

    One that is active in too few rows for its median keeps weight 1, or less if that is
    more than ``MOST`` in one of them. ``reached`` is the ratio over all rows that the
    weight gives, beside its ``target``.
    """
    found: dict[str, Row] = {}
    for group in groups:
        for name in group:
            here = [ratio(r, name) for r in rows if name in r["terms"]]
            active = [x for x in here if x > 0]
            row: Row = dict(rows=len(rows), active=len(active), at_limit=False)
            weight = 1.0
            if active and len(active) >= FEWEST * len(rows):
                usual, high = median(active), float(np.quantile(active, 0.95))
                target, part = SHARE / len(group), len(active) / len(rows)
                even = target / (part * usual)
                weight = min(even, MOST / high)
                row |= dict(median=usual, high=high, capped=weight < even)
                row["at_limit"] = weight > limits[name]
                weight = min(weight, limits[name])
                row |= dict(target=target, reached=weight * part * usual)
            elif active:
                weight = min(1.0, MOST / max(active))
                row |= dict(high=max(active), capped=weight < 1)
            found[name] = row | dict(weight=float(f"{weight:.2g}"))
    return found


def weights(rows: Sequence[Row]) -> dict[str, Row]:
    """Of the losses of E036."""
    found = share_out(rows, GROUPS, LIMITS, ratio)
    # In the settings the time until a contact counts within the event loss.
    share = found["tte"]["weight"] / found["heatmap"]["weight"]
    found["tte"]["within_event"] = float(f"{share:.2g}")
    return found


def at_limit(found: dict[str, Row]) -> list[str]:
    return [
        f"{name}: {row['weight']:g} is the largest weight that it may have. It reaches a "
        f"ratio of {row['reached']:.2g} over all rows, and not its {row['target']:g}"
        for name, row in found.items()
        if row["at_limit"]
    ]


def floor_weight(start: float, largest: float) -> Row:
    """``start`` is its mean loss with a fresh network, and ``largest`` its largest ratio
    at update ``EARLY``. Both count ``s``."""
    bounds = dict(limit=LIMITS["floor"], start=AT_START / start)
    if largest > 0:
        bounds["early"] = MOST / largest
    decided_by = min(bounds, key=lambda name: bounds[name])
    weight = float(f"{bounds[decided_by]:.2g}")
    return dict(
        start=start,
        largest=largest,
        bounds=bounds,
        decided_by=decided_by,
        weight=weight,
    )


def require_alike(measured: Row, start: Row, early: Row) -> None:
    """The three reports are of the same settings, contacts, views and times."""
    if measured["step"] != STEP or "weights" not in measured:
        raise ValueError(f"Expected the measurement of update {STEP}")
    if early["step"] != EARLY or not early["reference"]:
        raise ValueError(f"Expected the reference of update {EARLY}")
    for name, report in dict(start=start, early=early).items():
        for key in ("config", "events_sha256"):
            if report[key] != measured[key]:
                raise ValueError(f"{name}: another {key} than in the measurement")
    seen = [[(r["name"], r["s"]) for r in x["rows"]] for x in (measured, early)]
    if seen[0] != seen[1]:
        raise ValueError("The reference has other views or times")


def settle(measured: Row, start: Row, early: Row) -> dict[str, Row]:
    """The weight of every loss, and what it makes of the loss at the start and of the
    ratios at update ``EARLY``. These two change the weight of the floor alone."""
    require_alike(measured, start, early)
    found = {}
    for name in NEEDS:
        ratios = [ratio(r, name) for r in early["rows"] if name in r["terms"]]
        active = [x for x in ratios if x > 0]
        begins = start["losses"][name]["mean"]
        row: Row = dict(weight=measured["weights"][name]["weight"])
        if name == "floor":
            row = floor_weight(begins, max(ratios, default=0.0))
        weight = row["weight"]
        row |= dict(at_start=begins * weight, early_active=len(active))
        if active:
            row |= dict(
                early_median=median(active) * weight,
                early_high=float(np.quantile(active, 0.95)) * weight,
                early_largest=max(active) * weight,
            )
        found[name] = row
    return found


def as_table(found: Mapping[str, Row]) -> str:
    """All of it with the weights."""
    lines = [
        f"| loss | weight | at the start | active at {EARLY} | median | 95% | largest |",
        "|---" * 7 + "|",
    ]
    for name, row in found.items():
        early = [row.get(f"early_{x}") for x in ("median", "high", "largest")]
        cells = [f"{x:.3g}" if x is not None else "–" for x in early]
        cells = [
            f"{row['weight']:g}",
            f"{row['at_start']:.3g}",
            str(row["early_active"]),
            *cells,
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measured", type=Path, required=True)
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--early", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    found = settle(*(load_json(p) for p in (args.measured, args.start, args.early)))
    save_json(found, args.output)
    print(as_table(found))
    print(json.dumps(found["floor"], indent=1))


if __name__ == "__main__":
    main()
