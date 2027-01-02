"""Made-up generations of the rally, and what scores them, without any file."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, cast

import numpy as np

from src.tasks.mono_scene_fm.rollout.conditions import Condition, Node, tree
from src.tasks.mono_scene_fm.rollout.foot_teacher import STATES, UNKNOWN, Feet
from src.tasks.mono_scene_fm.rollout.generations import Kept
from src.tasks.mono_scene_fm.rollout.readings import Scorer
from src.tasks.mono_scene_fm.rollout.tables import Files, Tables
from src.tasks.mono_scene_fm.selfcorrect.contacts import EventTable, Known
from src.tasks.mono_scene_fm.selfcorrect.network import JOINTS, present
from src.tasks.mono_scene_fm.selfcorrect.objective import on_court
from src.tasks.mono_scene_fm.training.data import Example
from tests.support.tasks.mono_scene_fm.rally import clip, known, rally
from tests.support.tasks.mono_scene_fm.rollout import (
    EveryFoot,
    StickSoles,
    decided,
    tiny,
)
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    DOUBLES,
    Sticks,
    statistics_of,
    stick_figure,
)

Change = Callable[[int, Node, Kept], None]


class RallyTable(EventTable):
    """The contacts of the rally in every clip."""

    def __init__(self, clips: Sequence[str]) -> None:
        self.clips = dict.fromkeys(clips, clip())

    def of(self, e: Example) -> Known:
        return known()


class KnownFeet(EveryFoot):
    """Like the real table, which cannot tell when a foot slides: unknown instead."""

    def of(self, example: Example) -> Feet:
        found = super().of(example)
        sliding = found.states == STATES.index("sliding")
        return found._replace(states=np.where(sliding, UNKNOWN, found.states))


def view(
    name: str = "match_001-clip_000", camera: str = "cam0", match: str = "match_001"
) -> Example:
    e = rally()
    posed = np.ones((e.frames, 4), bool)
    row = dict(
        e.row,
        clip=name,
        camera=camera,
        match=match,
        split="val",
        file=f"{name}-{camera}.npz",
    )
    teacher = e.teacher | dict(
        player_smpl_valid=posed, body_camera_matches=np.ones(4, bool)
    )
    return replace(e, row=row, teacher=teacher)


def scorer(clips: Sequence[str] = ("match_001-clip_000",)) -> Scorer:
    tables = Tables(Files(RallyTable(clips), KnownFeet()), StickSoles())
    body = cast(Any, stick_figure)
    data = cast(Any, None)  # the views are made here
    return Scorer(decided(tiny()), data, tables, Sticks(), body, statistics_of(rally()))


def perfect(
    e: Example, conditions: Sequence[Condition], change: Change | None = None
) -> tuple[dict[str, Any], Kept]:
    """As if every step had seen the teacher, but for what ``change`` does to a step."""
    nodes, paths = tree(conditions, 16)
    slots = e.player_slots or DOUBLES
    truth = on_court(e.target(), present(slots))
    kept = Kept.empty(len(nodes), e.frames, sum(slots))
    for array, x in zip(kept[:3], truth, strict=True):
        array[:] = x.numpy()
    for array in kept[3:]:
        array[:] = 0
    for i, node in enumerate(nodes):
        if change is not None:
            change(i, node, kept)
    rows = []
    for node in nodes:
        row = node._asdict() | dict(step_seconds=0.5, step_peak=3_000_000_000)
        if node.read is not None and node.read.redrawn:
            row |= dict(redraw_seconds=2.0, redraw_peak=5_000_000_000)
        rows.append(row)
    record = dict(
        slots=list(slots),
        frames=e.frames,
        video_seconds=1.0,
        film_bytes=1_000_000_000,
        nodes=rows,
        conditions=paths,
    )
    return record, kept


def swapped(kept: Kept) -> Kept:
    """The two near players have changed places."""
    order = [1, 0, 2, 3]
    spread = kept.log_variance.copy()
    body = spread[:, :, 1:].reshape(*spread.shape[:2], 4, JOINTS, 2)[:, :, order]
    spread[:, :, 1:] = body.reshape(*spread.shape[:2], -1, 2)
    return kept._replace(
        players=kept.players[:, :, order],
        static=kept.static[:, order],
        log_variance=spread,
        hitter=kept.hitter[:, :, order],
        feet=kept.feet[:, :, order],
    )
