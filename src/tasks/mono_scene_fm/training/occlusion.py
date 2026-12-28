"""Contiguous times without 2D detections: E030 and E033 training, E026 Web val scoring.

A hidden detection looks exactly like a missing one. The model never sees a flag,
and the losses keep the original observations.
"""

from __future__ import annotations

import random
from typing import NamedTuple

import torch
from torch import Tensor

from ..models.transformer import PlayerSlots
from ..skeleton.store import Skeleton

# Segment lengths in times of the 30 Hz table, uniform: 0.17 to 1 second.
SHORTEST, LONGEST = 5, 30


class Hidden(NamedTuple):
    players: Tensor  # F,4 bool
    ball: Tensor  # F bool


def draw_hidden(
    coverage: float, frames: int, slots: PlayerSlots, rng: random.Random
) -> Hidden:
    """Half the segments hide everything, a quarter one player, a quarter the ball.

    Segments start with the same probability at every time, also before the clip, so
    the first and last times are hidden as often as the others. ``coverage`` is the
    expected number of segments over a time. They may overlap.
    """
    players = torch.zeros(frames, 4, dtype=torch.bool)
    ball = torch.zeros(frames, dtype=torch.bool)
    present = [i for i, used in enumerate(slots) if used]
    start_rate = coverage * 2 / (SHORTEST + LONGEST)
    for start in range(1 - LONGEST, frames):
        if rng.random() >= start_rate:
            continue
        end = start + rng.randint(SHORTEST, LONGEST)
        times = slice(max(start, 0), max(end, 0))
        target = rng.choice(("all", "all", "player", "ball"))
        if target == "all":
            players[times] = True
        elif target == "player" and present:
            players[times, rng.choice(present)] = True
        if target in ("all", "ball"):
            ball[times] = True
    return Hidden(players, ball)


def hide(pose: Skeleton, ball_2d: Tensor, hidden: Hidden) -> tuple[Skeleton, Tensor]:
    """Coordinates, scores and flags of hidden detections all become zero."""
    players = ~hidden.players.to(pose.joints.device)
    ball = ~hidden.ball.to(ball_2d.device)
    joints = pose.joints * players[:, :, None, None]
    return Skeleton(joints, pose.camera), ball_2d * ball[:, None]


def detection_counts(
    pose: Skeleton, ball_2d: Tensor, hidden: Hidden
) -> dict[str, dict[str, object]]:
    """Valid joints per slot and valid ball points, before hiding and among the hidden.

    A detection that was missing already is in neither count.
    """
    joints, ball = pose.joints[..., 3] > 0, ball_2d[:, 3] > 0

    def count(joints: Tensor, ball: Tensor) -> dict[str, object]:
        return dict(players=joints.sum((0, 2)).tolist(), ball=int(ball.sum()))

    return dict(
        valid_detections=count(joints, ball),
        hidden_detections=count(
            joints & hidden.players.to(joints.device)[..., None],
            ball & hidden.ball.to(ball.device),
        ),
    )
