"""The views for the generation that draws after every step, with the errors of its steps.

It takes most of a minute for a view, so it gets 59 of the 155: two cameras of every clip
of match_001, and one of every clip of match_006. The clips come in the order of their
names and their cameras in turns. No error has a say in it. The list is in ``PLAN``, and
has to be what this rule gives.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from src.tennis_scene.analytics.ingest.input_files import json_object

from ..features.inputs import Row
from .config import CONFIGS
from .curves import in_turns

PLAN = CONFIGS / "e035-causes.json"
CAMERAS = dict(match_001=2, match_006=1)


def chosen(scored: Mapping[str, Sequence[Row]]) -> list[tuple[str, str]]:
    """The set and the file of each view, in the order to generate them: the two matches
    side by side, so that any first part of the list is fair."""
    if scored.keys() != CAMERAS.keys():
        raise ValueError(f"Expected the views of {', '.join(CAMERAS)}")
    placed = []
    for part, rows in scored.items():
        names = sorted(rows, key=lambda r: (str(r["clip"]), str(r["camera"])))
        views = in_turns(names)[: CAMERAS[part] * len({r["clip"] for r in rows})]
        placed += [((i + 0.5) / len(views), part, r) for i, r in enumerate(views)]
    return [(part, r["file"]) for _, part, r in sorted(placed, key=lambda x: x[0])]


def planned(scored: Mapping[str, Sequence[Row]]) -> list[tuple[str, str]]:
    found = chosen(scored)
    if [file for _, file in found] != json_object(PLAN.read_bytes(), "plan")["views"]:
        raise ValueError(f"{PLAN.name} has other views than the rule gives")
    return found
