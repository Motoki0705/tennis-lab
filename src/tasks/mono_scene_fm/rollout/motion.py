"""How the players move and stand, and how far a hitter is from the ball (#5081 §3.5).

All losses are of one estimate in metres, and in FP32. Each has a value, which is zero
without a target, and the number of targets behind it. The weight of the time and that of
the loss are not in here. What counts is fixed by the teacher, before any prediction: the
network cannot evade a loss by another state of a foot or another hitter.

The motion follows that of the teacher and is not pulled to zero. Two frames count as
neighbours only 1/30 of a second apart: where a video was brought to 30 Hz, some are closer.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from pydantic import NonNegativeFloat, PositiveFloat
from torch import Tensor
from torch.nn import functional as F

from src.utils.geometry.rotation_conversions import (
    matrix_to_axis_angle,
    rotation_6d_to_matrix,
)

from ..models.state import Scene
from ..selfcorrect.config import Strict
from ..selfcorrect.contacts import RATE, SAME, SHOT, Known, Targets, inside
from ..selfcorrect.physics import AtContacts, huber, mean
from ..training.data import Example
from .foot_teacher import UNKNOWN, Feet

STEP = 2 / RATE  # seconds between two frames of a view
COCO_WRISTS = (9, 10)  # left and right, of the 17 triangulated joints


class PlayerSettings(Strict):
    """A residual counts squared up to its scale, and in proportion beyond it."""

    pelvis_scale: PositiveFloat  # m/s
    turn_scale: PositiveFloat  # rad/s
    turn_change_scale: PositiveFloat  # rad/s^2
    floor_allowance: NonNegativeFloat  # m, below where the soles of the teacher stand
    floor_scale: PositiveFloat  # m
    slide_scale: PositiveFloat  # m/s

    reach_delta: PositiveFloat  # m
    # The distance of the teacher is a target if the two flights around the shot meet,
    # and if the triangulated wrist is where the body of the teacher has it. Metres. A
    # serve has one flight, as no toss counts, and then only the wrist is compared.
    reach_ball_gap: PositiveFloat
    reach_wrist_gap: PositiveFloat


class Mean(NamedTuple):
    value: Tensor
    number: Tensor  # of the targets behind it

    @classmethod
    def of(cls, values: Tensor, use: Tensor, weights: Tensor | None = None) -> Mean:
        found: Tensor = mean(values, (use if weights is None else weights).float())
        return cls(found, use.sum())


# Motion


def turning(players: Tensor) -> Tensor:
    """[F-1,P,22,3] rad/s from [F,P,135]: how each joint turns in its parent, as
    Log(R_k^T R_k+1) in its own axes. The first is the whole body on the court."""
    rotation = rotation_6d_to_matrix(players[..., 3:].unflatten(-1, (22, 6)))
    step: Tensor = matrix_to_axis_angle(rotation[:-1].mT @ rotation[1:])
    return step / STEP


def change(values: Tensor) -> Tensor:
    return (values[1:] - values[:-1]) / STEP


class PlayerTargets(NamedTuple):
    """Of one view, with F frames, P players on the court and K points of a sole."""

    pelvis: Tensor  # F-1,P,3: m/s
    pelvis_use: Tensor  # F-1,P
    turn: Tensor  # F-1,P,22,3
    turn_use: Tensor  # F-1,P
    turn_change_use: Tensor  # F-2,P
    states: Tensor  # F,P,2
    floor: Tensor  # P: the height of the soles of the teacher when they stand
    floor_use: Tensor  # F,P
    still: Tensor  # F-1,P,2,K: the points that stay where they are until the next frame
    irregular: Tensor  # differences of two frames that are closer, for the log


def player_targets(
    truth: Scene,
    posed: Tensor,  # F,P: the weights of the pose
    pelvis: Tensor,  # F,P: and of the position alone
    seconds: Tensor,  # F
    feet: Feet,
    who: Sequence[int],
) -> PlayerTargets:
    device, slots = truth.ball.device, list(who)
    regular = ((seconds[1:] - seconds[:-1] - STEP).abs() <= SAME)[:, None]

    def pairs(use: Tensor) -> Tensor:
        return (use[1:] > 0) & (use[:-1] > 0) & regular

    turns = pairs(posed)
    floor = torch.as_tensor(feet.floor[slots], dtype=torch.float32, device=device)
    states = torch.as_tensor(feet.states[:, slots], device=device)
    still = torch.as_tensor(feet.still[:, slots], device=device)
    return PlayerTargets(
        change(truth.players[..., :3]),
        pairs(pelvis),
        turning(truth.players),
        turns,
        turns[1:] & turns[:-1],
        torch.where(posed[..., None] > 0, states, UNKNOWN),
        floor.nan_to_num(),
        (posed > 0) & floor.isfinite(),
        still & turns[..., None, None],
        (~regular).sum(),
    )


def player_losses(
    found: Scene, soles: Tensor, targets: PlayerTargets, cfg: PlayerSettings
) -> dict[str, Mean]:
    """``soles`` [F,P,2,K,3] are those of ``found``."""
    t, turn = targets, turning(found.players)
    wrong_pelvis = change(found.players[..., :3]) - t.pelvis
    wrong_turn = turn - t.turn
    below = t.floor[:, None, None] - cfg.floor_allowance - soles[..., 2]
    moved = change(soles[..., :2])
    feet = t.still.any(-1)
    # Every foot counts the same, on however many points it stands.
    share = t.still / t.still.sum(-1, keepdim=True).clamp_min(1)
    return dict(
        pelvis=Mean.of(huber(wrong_pelvis, cfg.pelvis_scale).mean(-1), t.pelvis_use),
        turn=Mean.of(huber(wrong_turn, cfg.turn_scale).mean((-1, -2)), t.turn_use),
        turn_change=Mean.of(
            huber(change(wrong_turn), cfg.turn_change_scale).mean((-1, -2)),
            t.turn_change_use,
        ),
        floor=Mean.of(
            huber(below.clamp_min(0), cfg.floor_scale).mean((-1, -2)), t.floor_use
        ),
        slide=Mean.of((huber(moved, cfg.slide_scale).mean(-1) * share).sum(-1), feet),
    )


def foot_state_loss(logits: Tensor, states: Tensor) -> Mean:
    """Cross entropy of [...,3] in the order of ``foot_teacher.STATES``."""
    known = states != UNKNOWN
    wrong = F.cross_entropy(
        logits.float().flatten(0, -2),
        states.flatten(),
        reduction="none",
        ignore_index=UNKNOWN,
    )
    return Mean.of(wrong, known.flatten())


# The distance at a shot


class ReachTargets(NamedTuple):
    """The R shots of a view with a known time, hitter and hand."""

    at: Tensor  # R: which contact
    who: Tensor  # R: which player on the court
    hand: Tensor  # R: 0 left, 1 right
    wrist: Tensor  # R,F: between the two frames around the contact
    sides: Tensor  # R,2: whether there is a flight before it, and after it
    distance: Tensor  # R: that of the teacher, in metres
    measured: Tensor  # R: whether it is a target. If not, the band is
    left_out: Tensor  # the other shots


class Reach(NamedTuple):
    value: Tensor
    number: Tensor  # of the next two together
    by_distance: Tensor
    by_band: Tensor
    left_out: Tensor
    metres: Tensor  # the mean distance, for the log


def meeting(at: AtContacts, reach: ReachTargets) -> Tensor:
    """[R,3]: the ball at the shot, from the flights that there are."""
    sides = reach.sides.float()[..., None]
    found: Tensor = (at.place[reach.at] * sides).sum(1) / sides.sum(1)
    return found


def at_shot(points: Tensor, reach: ReachTargets) -> Tensor:
    """[R,3] of the hitting hand, from [F,P,2,3]."""
    return torch.einsum("rf,frc->rc", reach.wrist, points[:, reach.who, reach.hand])


def reach_targets(
    example: Example,
    known: Known,
    targets: Targets,
    at: AtContacts,  # of the ball of the teacher
    wrists: Tensor,  # F,P,2,3: of the body of the teacher
    who: Sequence[int],
    cfg: PlayerSettings,
) -> ReachTargets:
    device = wrists.device
    use = targets.reach_hands.sum(1) == 1
    index = targets.reach_at[use]
    shots = (targets.kinds == SHOT).sum()
    empty = torch.zeros(len(index), device=device)
    reach = ReachTargets(
        index,
        targets.reach_who[use],
        targets.reach_hands[use].int().argmax(1),
        targets.reach_wrist[use],
        targets.sides[index],
        empty,
        empty.bool(),
        shots - len(index),
    )
    wrist = at_shot(wrists, reach)
    seconds = torch.as_tensor(example.teacher["cam0_frame"]).double().numpy() / RATE
    wrong = torch.as_tensor(inside(seconds, known.disorder) >= 0, device=device)
    if known.estimated is None:
        raise ValueError(f"{example.name}: unknown which balls are estimated")
    wrong[list(known.estimated)] = True
    guessed = ((targets.fit[index] != 0).any(2) & wrong).any((1, 2))
    gap = torch.linalg.vector_norm(at.place[index, 0] - at.place[index, 1], dim=-1)
    met = ~guessed & (~reach.sides.all(1) | (gap <= cfg.reach_ball_gap))

    def triangulated(name: str) -> Tensor:
        array = example.teacher[name][:, list(who)][:, :, list(COCO_WRISTS)]
        return torch.as_tensor(array, device=device)

    seen = triangulated("player_kp_3d_vis")[:, reach.who, reach.hand]  # F,R
    both = (seen.T | (reach.wrist == 0)).all(1)
    apart = at_shot(triangulated("player_kp_3d").float(), reach) - wrist
    near = torch.linalg.vector_norm(apart, dim=-1) <= cfg.reach_wrist_gap
    return reach._replace(
        distance=torch.linalg.vector_norm(wrist - meeting(at, reach), dim=-1),
        measured=met & both & near,
    )


def reach_loss(
    at: AtContacts,
    wrists: Tensor,
    reach: ReachTargets,
    *,
    band: tuple[float, float],
    delta: float,
) -> Reach:
    """``at`` and ``wrists`` are of the estimate. Every shot has one of the two losses."""
    distance = torch.linalg.vector_norm(
        at_shot(wrists, reach) - meeting(at, reach), dim=-1
    )
    wrong = F.huber_loss(distance, reach.distance, reduction="none", delta=delta)
    least, most = band
    beyond = (least - distance).clamp_min(0) + (distance - most).clamp_min(0)
    every = torch.ones_like(reach.measured)
    value, number = Mean.of(torch.where(reach.measured, wrong, beyond**2), every)
    return Reach(
        value,
        number,
        reach.measured.sum(),
        (~reach.measured).sum(),
        reach.left_out,
        Mean.of(distance.detach(), every).value,
    )
