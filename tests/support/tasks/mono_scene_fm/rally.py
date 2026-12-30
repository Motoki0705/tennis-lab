"""A rally whose truth is known: a ball that falls with drag, and is hit and bounces.

Its frames are those of a video that was brought to 30 Hz: one step has half the length.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from functools import cache
from typing import Any

import numpy as np
import torch

from src.tasks.mono_scene_fm.models.transformer import PlayerSlots
from src.tasks.mono_scene_fm.selfcorrect.config import (
    CONDITIONS,
    EventSettings,
    PhysicsSettings,
    load,
)
from src.tasks.mono_scene_fm.selfcorrect.contacts import (
    KINDS,
    RATE,
    EventTable,
    Known,
    as_seen,
)
from src.tasks.mono_scene_fm.training.data import Example
from tests.support.tasks.mono_scene_fm.selfcorrect import DOUBLES, SINGLES, example

DRAG, RADIUS, BOUNCE = 0.012, 0.033, 0.75
# The contacts in frames of cam0, and the play around them.
SERVE, FIRST, RETURN, SECOND, END = 21.0, 74.4, 98.7, 160.3, 190.0
KNOWN = [SERVE - 6, SECOND + 20]
FRAMES = 100


def settings() -> tuple[EventSettings, PhysicsSettings]:
    cfg = load(CONDITIONS["e036-e"])
    assert cfg.events is not None and cfg.physics is not None
    events = cfg.events.model_copy(update=dict(drag=DRAG))
    physics = cfg.physics.model_copy(
        update=dict(radius=RADIUS, restitution=(BOUNCE, BOUNCE))
    )
    return events, physics


def clock(frames: int = FRAMES, half: int = 40) -> np.ndarray:
    """[F] frames of cam0: two apart, and one apart after ``half``."""
    steps = np.full(frames, 2.0)
    steps[0], steps[half] = 0, 1
    return steps.cumsum()


def fly(place: np.ndarray, velocity: np.ndarray, seconds: float) -> np.ndarray:
    """Place and velocity after the time, with the midpoint rule in short steps."""

    def change(state: np.ndarray) -> np.ndarray:
        v = state[1]
        return np.stack((v, np.array([0, 0, -9.81]) - DRAG * np.linalg.norm(v) * v))

    state, count = np.stack((place, velocity)), max(1, int(np.ceil(seconds / 2e-3)))
    for _ in range(count):
        h = seconds / count
        state = state + h * change(state + h / 2 * change(state))
    return state


def path(time: Sequence[float] | np.ndarray) -> np.ndarray:
    """[F,3] at frames of cam0: a shot, a bounce, the return, and its bounce."""
    legs = []

    def leave(at: float, place: np.ndarray, velocity: np.ndarray, until: float) -> None:
        legs.append((at, place, velocity, until))

    def bounce_at(at: float, x: float, y: float, end: float, since: float) -> None:
        """The flight that is at the ground there and then, found by shooting."""
        begin = legs_start[since]
        v = (np.array([x, y, RADIUS]) - begin) / ((at - since) / RATE)
        for _ in range(60):
            v = v + (np.array([x, y, RADIUS]) - fly(begin, v, (at - since) / RATE)[0])
        leave(since, begin, v, at)
        place, fall = fly(begin, v, (at - since) / RATE)
        leave(at, place, fall * np.array([0.8, 0.8, -BOUNCE]), end)

    legs_start = {SERVE: np.array([0.5, -11.5, 2.4])}
    bounce_at(FIRST, -1.0, 6.0, RETURN, SERVE)
    at, place, velocity, _ = legs[-1]
    legs_start[RETURN] = fly(place, velocity, (RETURN - at) / RATE)[0]
    bounce_at(SECOND, 2.0, -7.0, END, RETURN)
    found = np.zeros((len(time), 3))
    for i, t in enumerate(time):
        # Before the serve and after the end, the ball rests.
        t = min(max(t, SERVE), END)
        at, place, velocity, _ = next(leg for leg in reversed(legs) if leg[0] <= t)
        found[i] = fly(place, velocity, (t - at) / RATE)[0]
    return found


def shot(name: str, frame: float, **changes: Any) -> dict[str, Any]:
    return (
        dict(
            id=name,
            kind="shot",
            frame=frame,
            side="near",
            hitter=0,
            hitter_state="person",
            hand="right",
        )
        | changes
    )


def clip() -> dict[str, Any]:
    """As in the table: the serve is by slot 1, the return by slot 2 with the left."""
    return dict(
        known={k: [KNOWN] for k in ("shot", "bounce", "net")},
        events=[
            shot("serve", SERVE, hitter=1),
            dict(id="first", kind="bounce", frame=FIRST),
            shot("return", RETURN, side="far", hitter=2, hand="left"),
            dict(id="second", kind="bounce", frame=SECOND),
        ],
        flights=[[SERVE, FIRST], [FIRST, RETURN], [RETURN, SECOND]],
        disorder=[],
    )


def known(
    table: dict[str, Any] | None = None,
    sides: int = 2,
    estimated: tuple[int, ...] = (),
) -> Known:
    found = as_seen(
        table or clip(), half_turn=False, flipped=False, players_per_side=sides
    )
    return found._replace(estimated=estimated)


@cache
def _ball() -> np.ndarray:
    return path(clock()).astype(np.float32)


def rally(slots: PlayerSlots = DOUBLES) -> Example:
    e = example(frames=FRAMES, slots=slots)
    time = clock()
    play = (time >= SERVE) & (time <= SECOND)
    teacher = e.teacher | dict(
        cam0_frame=time,
        ball_3d=_ball().copy(),
        ball_weight=play.astype(np.float32),
        ball_in_play=play,
    )
    row = dict(e.row, players_per_side=1 if slots == SINGLES else 2)
    return replace(e, teacher=teacher, row=row)


def ball_of(e: Example) -> torch.Tensor:
    return torch.tensor(e.teacher["ball_3d"])


class EveryClip(EventTable):
    """No file: a shot shortly after the beginning of every view, and the ball in the air
    from there on."""

    def __init__(self) -> None:
        pass

    def of(self, e: Example) -> Known:
        end = 2.0 * e.frames + 3
        table = dict(
            known={kind: [[0, end]] for kind in KINDS},
            events=[shot("a", 1.1), dict(id="b", kind="bounce", frame=end)],
            flights=[[1.1, end]],
            disorder=[],
        )
        slots = e.player_slots or DOUBLES
        return known(table, 1 if sum(slots) == 2 else 2)
