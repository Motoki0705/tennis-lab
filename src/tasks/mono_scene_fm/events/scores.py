"""What a predicted scene does to the ball and to the hands, between contacts and at them.

Every condition is measured with the same labels, contacts and numbers, also those that
never heard of a contact. The contacts are those of ``allmatch-events-v1``, never those
that a network has found. Everything of the ball is taken only at the scored times of the
teacher, except the distance from the hand to the ball: the time and the hitter are known
for every shot, so every shot counts there.

The numbers below were fixed before any prediction of E036 was scored. They are values
that E036-values.md decided from the training clips. No score changes them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import factorial
from typing import NamedTuple, TypeAlias

import numpy as np
import torch
from numpy.typing import NDArray

from ..evaluation.body import Motion
from ..evaluation.metrics import Metrics, avg, distance
from ..features.inputs import Row
from ..selfcorrect.config import CONDITIONS, EventSettings, load
from ..selfcorrect.contacts import (
    SAME,
    SHOT,
    Known,
    Targets,
    as_seen,
    inside,
    of_view,
)
from ..selfcorrect.network import present
from ..selfcorrect.objective import WRISTS
from ..selfcorrect.physics import at_contacts
from ..training.data import Example
from .measure import bending, outside, with_values
from .sources import FPS, KINDS

Vector: TypeAlias = NDArray[np.float64]
Mask: TypeAlias = NDArray[np.bool_]

NEAR = 4 / FPS  # seconds: two frames of 30 Hz on both sides of a contact
STRIDE = 3  # frames on both sides, for an acceleration above the noise of the teacher
CLEAR = 0.017  # seconds beside a contact that no difference uses
DRAG = 0.029  # per metre
DRAG_OF = dict(soft=0.031, hard=0.025)  # what the two kinds of ball had by themselves
RADIUS = 0.033  # metres
REACH = (0.35, 0.90)  # metres from the wrist to the ball
SIDE = dict(side_gap=0.0, side_window=0.25, side_frames=3, one_side=0.5)
# The thirds of the training views, rounded: the height of the ball and its depth in m.
HEIGHTS, DEPTHS = (1.0, 2.0), (16.0, 23.0)
SOFT = ("match_001",)  # of the scored matches
PARTS = ("flight", "contact", "before", "other")  # of the scored times of the ball


def fits() -> EventSettings:
    """How the ball at a contact follows from the flights beside it."""
    settings = load(CONDITIONS["e036-d"]).events
    if settings is None:
        raise ValueError("Condition D has contacts")
    return with_values(settings, drag=DRAG, reach=REACH, **SIDE)


def rate(time: Vector, x: Vector, order: int, stride: int = 1) -> Vector:
    """The derivative of the curve through ``order + 1`` frames, from each first one."""
    last = max(0, len(time) - order * stride)
    times = [time[i * stride : last + i * stride] for i in range(order + 1)]
    values = [x[i * stride : last + i * stride] for i in range(order + 1)]
    for k in range(1, order + 1):
        values = [
            (b - a) / (times[i + k] - times[i])[:, None]
            for i, (a, b) in enumerate(zip(values, values[1:], strict=False))
        ]
    return factorial(order) * values[0]


def together(group: NDArray[np.int64], use: Mask, order: int, stride: int = 1) -> Mask:
    """Whether each first frame and those after it are used and of one group."""
    last = max(0, len(group) - order * stride)
    marked = np.where(use, group, -1)
    frames = np.stack(
        [marked[i * stride : last + i * stride] for i in range(order + 1)]
    )
    found: Mask = (frames == frames[0]).all(0) & (frames[0] >= 0)
    return found


@dataclass(frozen=True)
class Around:
    """The scored times of a view, and where its contacts are."""

    seconds: Vector
    seen: Mask  # the ball has a label, and the label is not wrong
    flight: NDArray[np.int64]  # which one, or -1
    between: NDArray[np.int64]  # how many contacts came before
    nearest: Vector  # seconds
    near: dict[str, Mask]  # by kind, within ``NEAR``

    @classmethod
    def of(cls, e: Example, known: Known) -> Around:
        seconds = e.teacher["cam0_frame"].astype(np.float64) / FPS
        at = np.array([c.seconds for c in known.contacts])
        kinds = np.array([c.kind for c in known.contacts])
        apart = np.abs(seconds[:, None] - at)
        return cls(
            seconds,
            e.teacher["ball_weight"] > 0,
            inside(seconds, known.flights),
            np.searchsorted(at, seconds),
            apart.min(1, initial=np.inf),
            {
                kind: (apart[:, kinds == k] <= NEAR + SAME).any(1)
                for k, kind in enumerate(KINDS)
            },
        )

    @property
    def free(self) -> Mask:
        """In a flight, and not beside a contact."""
        found: Mask = (self.flight >= 0) & ~np.any(list(self.near.values()), axis=0)
        return found


class Found:
    """The mean of every measure, and of how many values it is one."""

    def __init__(self) -> None:
        self.metrics: Metrics = {}
        self.counts: dict[str, int] = {}

    def add(self, name: str, values: NDArray[np.generic]) -> None:
        if name in self.metrics:
            raise ValueError(f"{name}: measured twice")
        self.metrics[name] = avg(values)
        self.counts[name] = int(values.size)


def of_the_ball(found: Found, around: Around, truth: Vector, ball: Vector) -> None:
    """Its place and velocity, in a flight and beside each kind of contact."""
    error = distance(ball, truth)
    step = distance(rate(around.seconds, ball, 1), rate(around.seconds, truth, 1))
    places = dict(flight=around.free, **around.near)
    for name, here in places.items():
        found.add(f"ball_m/{name}", error[around.seen & here])
        # No step goes over a contact. What the ball does there is ``change_mps``.
        pair = together(around.between, around.seen & here, 1)
        found.add(f"velocity_mps/{name}", step[pair])


def of_the_parts(
    found: Found,
    around: Around,
    known: Known,
    scored: Mask,
    truth: Vector,
    ball: Vector,
) -> None:
    """The scored times of the main error, each of them in one part. ``ball_part_m`` are
    the summands of that error: a part of it for each part of the times."""
    error, time = distance(ball, truth), around.seconds
    beside: Mask = np.any(list(around.near.values()), axis=0)
    # Before the first contact of a play the ball is held or tossed.
    play = inside(time, known.known[SHOT])
    begins = np.append(known.known[SHOT][:, 0], -np.inf)[play]
    latest = np.array([-np.inf, *(c.seconds for c in known.contacts)])[around.between]
    before = latest < begins
    parts = dict(
        flight=around.seen & around.free,
        contact=around.seen & beside,
        before=around.seen & ~around.free & ~beside & before,
    )
    # After the last contact, or where the ball of the teacher is wrong.
    parts["other"] = scored & ~np.any(list(parts.values()), axis=0)
    for name in PARTS:
        found.add(f"ball_part_m/{name}", (error * parts[name])[scored])
    for name in PARTS[1:]:  # ``of_the_ball`` has the flight
        found.add(f"ball_m/{name}", error[parts[name]])


def of_the_flight(
    found: Found, around: Around, truth: Vector, ball: Vector, own_drag: float
) -> None:
    time, use = around.seconds, around.seen & (around.nearest >= CLEAR - SAME)
    three = together(around.flight, use, 2, STRIDE)
    a, b = (rate(time, x, 2, STRIDE)[three] for x in (ball, truth))
    found.add("acceleration_mps2", distance(a, b))
    four, next_three = (together(around.flight, use, n) for n in (3, 2))
    for end, x in (("", ball), ("_teacher", truth)):
        jerk = np.linalg.norm(rate(time, x, 3)[four], axis=-1)
        found.add(f"jerk_mps3{end}", jerk)
        for name, drag, stride, keep in (
            ("motion_mps2", DRAG, STRIDE, three),
            ("motion_own_drag_mps2", own_drag, STRIDE, three),
            ("motion_next_frame_mps2", DRAG, 1, next_three),
        ):
            left = bending(time, x, stride, drag)[1][keep]
            found.add(f"{name}{end}", np.linalg.norm(left, axis=-1))
        found.add(f"under_floor{end}", x[around.seen, 2] < RADIUS)


def bands(
    found: Found, e: Example, around: Around, truth: Vector, ball: Vector
) -> None:
    """The error of the ball by the height and the depth that it has."""
    camera = e.camera()
    depth = truth @ camera.rotation[2] + camera.translation[2]
    error = distance(ball, truth)
    for name, values, edges in (
        ("height", truth[:, 2], HEIGHTS),
        ("depth", depth, DEPTHS),
    ):
        band = np.digitize(values, edges)
        for i in range(len(edges) + 1):
            found.add(f"ball_m/{name}_{i}", error[around.seen & (band == i)])


def of_the_contacts(
    found: Found, targets: Targets, truth: Vector, ball: Vector
) -> list[Row]:
    """What the ball does at a contact with a flight on both sides."""
    kinds, both = targets.kinds.numpy(), targets.sides.all(1).numpy()
    place, velocity = (
        [x.double().numpy() for x in parts]
        for parts in zip(
            *(
                at_contacts(torch.from_numpy(x).float(), targets, DRAG)
                for x in (ball, truth)
            ),
            strict=True,
        )
    )
    change, right = (v[:, 1] - v[:, 0] for v in velocity)
    size = np.square(right).sum(-1)
    wrong = distance(change, right)
    # 1 for the whole change of the teacher, 0 for a ball that flies on.
    kept = np.divide(
        (change * right).sum(-1), size, where=both, out=np.zeros(len(both))
    )
    gaps = [distance(p[:, 0], p[:, 1]) for p in place]
    for k, kind in enumerate(KINDS):
        here = both & (kinds == k)
        found.add(f"change_mps/{kind}", wrong[here])
        found.add(f"change_kept/{kind}", kept[here])
        found.add(f"gap_m/{kind}", gaps[0][here])
        found.add(f"gap_m/{kind}_teacher", gaps[1][here])
    bounced = both & (kinds == KINDS.index("bounce"))
    height, right_height = (p[bounced, :, 2].mean(1) for p in place)
    found.add("bounce_height_m", np.abs(height - right_height))
    found.add("bounce_off_floor_m", np.abs(height - RADIUS))
    found.add("bounce_off_floor_m_teacher", np.abs(right_height - RADIUS))
    return [
        dict(contact=int(i), change_mps=float(wrong[i]), change_kept=float(kept[i]))
        for i in np.flatnonzero(both)
    ]


def hands(motion: Motion) -> Vector:
    """[F,4,2,3]: the wrists on the court."""
    joints: Vector = motion.relative + motion.pelvis[..., None, :]
    return joints[:, :, list(WRISTS)].astype(np.float64)


class Shots(NamedTuple):
    """At the time of every shot of which the hitter is known."""

    apart: Vector  # R: metres from the ball to the wrist of the hand that hit
    hand: Vector  # R,3: this wrist
    nearest: Vector  # R: to the nearer wrist of the hitter
    others: Vector  # R: to the nearest wrist of anybody else


def at_shots(targets: Targets, ball: Vector, wrists: Vector) -> Shots:
    """``wrists`` [F,P,2,3] has the players that ``targets`` counts."""
    if (targets.reach_hands.sum(1) != 1).any():
        raise ValueError("Expected to know the hand of every scored shot")
    sides = targets.sides[targets.reach_at].float()[..., None]
    at = at_contacts(torch.from_numpy(ball).float(), targets, DRAG)
    place = (at.place[targets.reach_at] * sides).sum(1) / sides.sum(1)
    everyone = torch.from_numpy(wrists).float()
    there = torch.einsum("rf,fphc->rphc", targets.reach_wrist, everyone)
    near = torch.linalg.vector_norm(there - place[:, None, None], dim=-1).amin(-1)
    row = torch.arange(len(place))
    hand = there[row, targets.reach_who][targets.reach_hands]
    others = near.clone()
    others[row, targets.reach_who] = torch.inf
    found = (
        torch.linalg.vector_norm(hand - place, dim=-1),
        hand,
        near[row, targets.reach_who],
        others.amin(-1),
    )
    return Shots(*(x.double().numpy() for x in found))


def beyond(apart: Vector) -> Vector:
    least, most = REACH
    found: Vector = np.maximum(least - apart, 0) + np.maximum(apart - most, 0)
    return found


def of_the_hands(
    found: Found,
    e: Example,
    who: Sequence[int],
    seen: Targets,
    every: Targets,
    truth: Motion,
    prediction: Motion,
) -> list[Row]:
    posed = e.teacher["player_smpl_valid"]
    right, wrists = hands(truth), hands(prediction)
    found.add("wrist_m", distance(wrists, right)[posed])
    relative = [
        m.relative[:, :, list(WRISTS)].astype(np.float64) for m in (prediction, truth)
    ]
    found.add("wrist_relative_mm", 1000 * distance(*relative)[posed])
    # Every shot, wherever the teacher has the ball or the player.
    shots = at_shots(every, prediction.ball.astype(np.float64), wrists[:, who])
    found.add("reach_outside", beyond(shots.apart) > 0)
    found.add("reach_beyond_m", beyond(shots.apart))
    found.add("reach_m", shots.apart)
    # And the shots where it has both, against the distance that it has there.
    own = at_shots(seen, prediction.ball.astype(np.float64), wrists[:, who])
    there = at_shots(seen, truth.ball.astype(np.float64), right[:, who])
    found.add("reach_wrong_m", np.abs(own.apart - there.apart))
    found.add("hit_wrist_m", distance(own.hand, there.hand))
    found.add("reach_outside_measured", beyond(own.apart) > 0)
    found.add("reach_outside_measured_teacher", beyond(there.apart) > 0)
    found.add("reach_m_measured", own.apart)
    found.add("reach_m_teacher", there.apart)
    found.add("reach_beyond_m_measured", beyond(own.apart))
    found.add("reach_beyond_m_teacher", beyond(there.apart))
    # Whether the scene itself shows who hit. The teacher has only the shots of ``own``.
    for name, some in {"": shots, "_measured": own, "_teacher": there}.items():
        found.add(f"hitter_is_nearest{name}", some.nearest < some.others)
        found.add(f"others_m{name}", some.others)
        found.add(f"others_in_reach{name}", some.others <= REACH[1])
    return [
        dict(contact=int(i), reach_m=float(a), others_m=float(b))
        for i, a, b in zip(every.reach_at, shots.apart, shots.others, strict=True)
    ]


def without_a_label(e: Example) -> Example:
    """As if the teacher had the ball and all players at every time."""
    t, slots = e.teacher, np.array(e.player_slots or (True,) * 4)
    weights = dict(
        ball_weight=np.ones_like(t["ball_weight"]),
        player_weight=np.broadcast_to(slots, t["player_weight"].shape).astype(float),
    )
    return replace(e, teacher=dict(t) | weights)


def known_in(clip: Row, e: Example) -> Known:
    """``clip`` is of the event table. The result is as the camera of ``e`` sees it."""
    return as_seen(
        clip,
        half_turn=bool(e.table["half_turn"]),
        flipped=False,
        players_per_side=e.row["players_per_side"],
    )


def score_contacts(
    e: Example, clip: Row, truth: Motion, prediction: Motion
) -> tuple[Metrics, dict[str, int], list[Row]]:
    """``prediction`` has the order of the teacher. The last result is by contact."""
    found, known = Found(), known_in(clip, e)
    who = present(e.player_slots or (True,) * 4)
    right_there = outside(
        [(d["first"], d["last"]) for d in clip["disorder"]],
        e.teacher["cam0_frame"].astype(np.float64),
    )
    ball_weight = e.teacher["ball_weight"] * right_there
    labelled = replace(e, teacher=dict(e.teacher) | dict(ball_weight=ball_weight))
    around = Around.of(labelled, known)

    def of(x: Example) -> Targets:
        return of_view(known, x, who, fits(), None, torch.device("cpu"))

    right, ball = (m.ball.astype(np.float64) for m in (truth, prediction))
    kind = "soft" if e.row["match"] in SOFT else "hard"
    of_the_ball(found, around, right, ball)
    of_the_parts(found, around, known, e.teacher["ball_weight"] > 0, right, ball)
    of_the_flight(found, around, right, ball, DRAG_OF[kind])
    bands(found, e, around, right, ball)
    targets, every = of(labelled), of(without_a_label(e))
    changes = of_the_contacts(found, targets, right, ball)
    reaches = of_the_hands(found, e, who, targets, every, truth, prediction)
    rows: dict[int, Row] = {}
    for row in (*changes, *reaches):
        i = row.pop("contact")
        contact = known.contacts[i]
        start = dict(id=contact.name, kind=KINDS[contact.kind], seconds=contact.seconds)
        rows.setdefault(i, start).update(row)
    return found.metrics, found.counts, [rows[i] for i in sorted(rows)]
