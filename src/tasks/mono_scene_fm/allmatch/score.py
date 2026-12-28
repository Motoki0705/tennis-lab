"""Generate and score all matches: match_001's validation views, and match_006 apart.

match_006 was filmed on the day, at the place and with the cameras of match_004,
match_005 and match_007. It is an unseen match, not an unseen place.

The labels were put into the slots of the input with the answer in hand, one order per
view (``teacher``), and ``score`` picks one more for the prediction. The report counts
both, and the changes of person inside a clip, which no fixed order can repair.

This runs beside the model and corrects nothing. ``compare`` scores the saved
predictions before and after post2 and compares the runs.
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

IDENTITY = [0, 1, 2, 3]


def names(rows: Sequence[Row], records: Mapping[str, Row]) -> Row:
    """How names were matched. ``rows`` are those of one run and generation seed."""
    orders: Row = dict(
        views=len(rows),
        labels_reordered=0,
        labels_moved_in_singles=0,
        predictions_reordered=0,
        views_with_changes_inside=0,
        changes_inside=0.0,
    )
    for row in rows:
        record = records[f"{row['clip']}-{row['camera']}.npz"]
        moved = record["order"] != IDENTITY
        doubles = "decided" in record["sides"]["near"]
        inside = row["metrics"]["id_switches"]
        orders["labels_reordered"] += moved and doubles
        orders["labels_moved_in_singles"] += moved and not doubles
        orders["predictions_reordered"] += row["order"] != IDENTITY
        orders["views_with_changes_inside"] += inside > 0
        orders["changes_inside"] += inside
    return orders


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
