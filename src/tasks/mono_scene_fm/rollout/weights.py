"""The rule that gives the weights of the losses of E038 from their measured gradients.

E038.md has registered it before any measurement. The likelihood follows #5081 §3.4, and
all others the rule of E036, see ``selfcorrect.weights``: the losses of a group share their
ratio to the basic ones equally, and none has more than ``MOST`` where it is active. What a
trained network gets right pulls at nothing. So no weight is above its limit, and none makes
its loss larger than ``AT_START`` in the network that the run begins with. E036 had this
last bound for the floor alone.

    python -m src.tasks.mono_scene_fm.rollout.weights GRADIENTS_JSON [--write]

shows what ``job.gradients`` has measured. With ``--write`` the weights go into the settings
of the run, and nothing there is undecided any more.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.utils.io import load_json

from ..features.inputs import Row
from ..selfcorrect.weights import AT_START, share_out
from .config import NAME, PATHS, PILOT, load
from .gradients import percentiles, usable, weight_of

HEADS = "heatmap", "tte", "hitter", "foot_state"
CONTACTS = (*HEADS, "reach")
BALL = "velocity", "dynamics", "bounce", "contact", "floor"
PLAYERS = (
    *("player_pelvis", "player_turn", "player_turn_change"),
    *("player_floor", "player_slide"),
)
GROUPS = CONTACTS, BALL, PLAYERS
LIMITS = {
    name: 2.0 if name in HEADS else 10.0 for name in (*CONTACTS, *BALL, *PLAYERS)
}


def ratio(row: Row, name: str) -> float:
    """Of a whole draw. The time of the flow is in the gradient already."""
    return float(row["terms"][name]["norm"] / row["base"]["norm"])


def weights(rows: Sequence[Row], start: Mapping[str, float]) -> dict[str, Row]:
    """``start`` has the mean of every loss at the first update of the run."""
    found = share_out(rows, GROUPS, LIMITS, ratio)
    for name, row in found.items():
        begins = start.get(name, 0.0)
        row["by_start"] = row["weight"] * begins > AT_START
        if row["by_start"]:
            row["weight"] = float(f"{AT_START / begins:.2g}")
        row["at_start"] = row["weight"] * begins
    likelihood = weight_of(rows)
    if likelihood["weight"] is not None:
        likelihood["weight"] = float(f"{likelihood['weight']:.2g}")
        likelihood["at_start"] = likelihood["weight"] * start["nll"]
    return dict(nll=likelihood, **found)


def settings(found: Mapping[str, Row]) -> Row:
    """By their names in the settings. The time until a contact counts within the loss of
    the contacts there."""
    weight = {name: row["weight"] for name, row in found.items()}
    return {
        "nll_weight": weight["nll"],
        "events.event_weight": weight["heatmap"],
        "events.tte_weight": float(f"{weight['tte'] / weight['heatmap']:.2g}"),
        "events.hitter_weight": weight["hitter"],
        "events.reach_weight": weight["reach"],
        "feet.state_weight": weight["foot_state"],
        **{f"physics.{name}_weight": weight[name] for name in BALL},
        "player_weights": {n.removeprefix("player_"): weight[n] for n in PLAYERS},
    }


def by_loss(rows: Sequence[Row]) -> dict[str, Row]:
    """The ratios of whole draws where a loss is active, for comparing measurements."""
    names = {name: None for row in rows for name in row["terms"]}
    found = {}
    for name in names:
        ratios, left_out = usable(
            (r["terms"][name]["norm"], r["base"]["norm"])
            for r in rows
            if name in r["terms"]
        )
        active = [x for x in ratios if x > 0]
        about: Row = dict(draws=len(rows), active=len(active), left_out=left_out)
        found[name] = about | percentiles(active)
    return found


def decided(config: Row, chosen: Row) -> Row:
    """The file of the settings with these values in the place of all undecided ones."""
    if set(chosen) != set(config["undecided"]):
        raise ValueError("Expected a value for everything that is undecided, and no other")
    found: Row = json.loads(json.dumps(config)) | dict(undecided=[])
    for name, value in chosen.items():
        *parts, last = name.split(".")
        place: Any = found
        for part in parts:
            place = place[part]
        if last not in place or value is None:
            raise ValueError(f"{name}: {value} has no place in the settings")
        place[last] = value
    return found


def as_text(config: Row) -> str:
    """As the files in ``configs`` are written: a list stays on one line."""
    text = json.dumps(config, indent=2, ensure_ascii=False)
    lists = re.compile(r"\[\s+([^\[\]{}]*?)\s+\]")
    return lists.sub(lambda m: f"[{' '.join(m[1].split())}]", text) + "\n"


def as_table(found: Mapping[str, Row]) -> str:
    lines = [
        "| 項 | 係数 | 効いている例 | 比の P50 | 比の P95 | 決めた条件 | 始めの損失×係数 |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for name, row in found.items():
        usual, high = row.get("median", row.get("p50")), row.get("high", row.get("p95"))
        limits = dict(by_start="始めの損失", at_limit="上限", capped="P95")
        by = next((text for key, text in limits.items() if row.get(key)), "目標")
        cells = [
            f"{row['weight']:g}",
            f"{row.get('active', row.get('used'))}/{row.get('rows', row.get('draws'))}",
            *("–" if x is None else f"{x:.3g}" for x in (usual, high)),
            by if usual is not None else "1 以下（例が少ない）",
            f"{row['at_start']:.3g}",
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measured", type=Path, help="gradients.json of the pilot")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = load_json(args.measured)
    if report["config"] != load(PILOT).record():
        raise ValueError("The gradients were measured with other settings")
    print(as_table(report["weights"]))
    if args.write:
        path = PATHS[NAME]
        path.write_text(as_text(decided(load_json(path), report["settings"])))
        load().require_decided()
        print(f"{path}: {report['settings']}")


if __name__ == "__main__":
    main()
