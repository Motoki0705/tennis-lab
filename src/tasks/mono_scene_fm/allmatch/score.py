"""Generate and score all matches: match_001's validation views, and match_006 apart.

match_006 was filmed on the day, at the place and with the cameras of match_004,
match_005 and match_007. It is an unseen match, not an unseen place.

The model names the two partners of a side by the rule of ``teacher``. The scores do not
ask it to: ``score`` picks for every side the order that is nearer to the labels, one for
the whole clip. The report counts the sides that it reordered, and how often the nearer
order changes inside a clip, which no fixed order can repair.

This runs beside the model and corrects nothing. ``tables`` scores the saved predictions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from src.tennis_scene.analytics.ingest.input_files import json_object

from ..evaluation.body import Body
from ..evaluation.report import evaluate
from ..features.inputs import Row
from ..models.state import Statistics
from ..models.transformer import Velocity
from ..training.data import Example
from .data import AllMatch

PAIRS = dict(near=slice(0, 2), far=slice(2, 4))


def names(rows: Sequence[Row], records: Mapping[str, Row]) -> Row:
    """How names were matched. ``rows`` are those of one run and generation seed.

    Only doubles have a choice. ``changes_inside`` counts a change for both partners, as
    the metric ``id_switches`` does.
    """
    found: Row = dict(
        views=len(rows),
        doubles=0,
        sides=0,
        sides_reordered=0,
        reordered=dict(near=0, far=0),
        views_with_changes_inside=0,
        changes_inside=0.0,
    )
    for row in rows:
        inside = row["metrics"]["id_switches"]
        doubles = bool(records[f"{row['clip']}-{row['camera']}.npz"]["sides"])
        moved = {k: row["order"][v] != [*range(4)][v] for k, v in PAIRS.items()}
        if not doubles and (inside or any(moved.values())):
            raise ValueError(f"{row['clip']}-{row['camera']}: singles have no partners")
        found["doubles"] += doubles
        found["sides"] += 2 * doubles
        found["sides_reordered"] += sum(moved.values())
        for side, value in moved.items():
            found["reordered"][side] += value
        found["views_with_changes_inside"] += inside > 0
        found["changes_inside"] += inside
    return found


def evaluate_allmatch(
    model: Velocity,
    stats: Statistics,
    data: AllMatch,
    examples: Mapping[str, list[Example]],
    body: Body,
    output: Path,
) -> Row:
    """One directory and one table per set. Nothing is averaged over both sets."""
    result = {}
    for name, own in examples.items():
        report = evaluate(model, stats, own, body, output / name, development=True)
        seed0 = json_object((output / name / "seed0.json").read_bytes(), "seed0")
        result[name] = dict(
            **report, names=names(seed0["examples"], data.teacher.records)
        )
    return result
