"""Score a model of all matches: match_001's validation views, and match_006 apart.

match_006 was filmed at the place and with the cameras of match_004, match_005 and
match_007, and partly on the same day. It is an unseen match, not an unseen court.

The labels were put into the slots of the input with the answer in hand, one order per
view (``teacher``), and ``score`` picks one more for the prediction. The report counts
both, and the changes of person inside a clip, which no fixed order can repair.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import json_object
from src.utils.io import save_json

from ..evaluation.body import Body
from ..evaluation.common import measure, over_rallies
from ..evaluation.report import aggregate, evaluate
from ..features.inputs import Row
from ..models.state import Scene, Statistics
from ..models.transformer import Velocity
from ..training.data import Example
from .data import AllMatch
from .inputs import recording_of

IDENTITY = [0, 1, 2, 3]


def names(rows: list[Row], records: Mapping[str, Row]) -> Row:
    """How names were matched. ``rows`` are those of seed 0."""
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
        rows: list[Row] = []
        for example in own:
            with np.load(output / name / f"predictions/{example.name}.npz") as saved:
                drawn = body(Scene.from_arrays(dict(saved)))
            rows.append(measure(example, body(example.target()), drawn, groups=False))
        save_json(dict(examples=rows), output / name / "measures.json")
        recordings: dict[str, list[Row]] = {}
        for row in rows:
            recordings.setdefault(recording_of(row["clip"]), []).append(row)
        result[name] = dict(
            **report,
            measures=aggregate(rows),
            by_recording={
                key: aggregate(group)["mean"] for key, group in recordings.items()
            },
            names=names(seed0["examples"], data.teacher.records),
        )
    return result


def compare(directories: Sequence[Path]) -> Row:
    """Paired differences of the runs of one group, over the rallies of each set."""
    runs = {
        directory.name: json_object(
            (directory / "summary.json").read_bytes(), "summary"
        )
        for directory in directories
    }
    datasets = [run["dataset"] for run in runs.values()]
    if any(dataset != datasets[0] for dataset in datasets):
        raise ValueError("The runs were scored on other versions")
    clips = {
        name: {
            part: found["measures"]["clips"] for part, found in run["result"].items()
        }
        for name, run in runs.items()
    }
    return dict(
        generation_seed=0,
        pairs={
            f"{left} minus {right}": {
                part: over_rallies(clips[left][part], clips[right][part])
                for part in clips[left]
            }
            for left, right in combinations(clips, 2)
        },
    )
