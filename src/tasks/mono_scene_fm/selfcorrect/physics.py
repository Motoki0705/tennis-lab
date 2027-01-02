"""The losses of the contacts (D) and of the flights between them (E), for one estimate.

``ball`` [F,3] and ``wrists`` [F,P,2,3] are the estimated end of the path in metres and in
the axes of the court. All of it is in FP32: a difference of three frames is a few
centimetres of a ball that is twenty metres away.

Every loss is a mean over the weights of its targets, and zero without any. The teacher
says when a contact was and whose it was, so the network cannot evade a loss by another
choice.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F

from src.utils.physics.ball.dynamics import BallField, acceleration

from .config import ContactSettings, EventSettings, PhysicsSettings
from .contacts import BOUNCE, Targets
from .network import Events

GRAVITY = 9.81
Terms = dict[str, Tensor]


def mean(values: Tensor, weights: Tensor) -> Tensor:
    total = weights.sum()
    return (values * weights).sum() / torch.where(total > 0, total, 1.0)


def huber(residual: Tensor, scale: float) -> Tensor:
    """Quadratic up to ``scale``. No unit is left."""
    x = residual / scale
    return F.huber_loss(x, torch.zeros_like(x), reduction="none", delta=1.0)


def falling(velocity: Tensor, drag: float) -> Tensor:
    zero = torch.zeros_like(velocity)
    k = velocity.new_tensor(drag)
    return acceleration(velocity, zero, BallField(GRAVITY, k, k * 0, zero))


def event_losses(found: Events, targets: Targets, cfg: ContactSettings) -> Terms:
    logits, until, hitter = (x.float() for x in found)
    heat = F.binary_cross_entropy_with_logits(logits, targets.heat, reduction="none")
    wrong = huber(until - targets.until, cfg.tte_scale)
    # Of all scores that of the hitter, or of both on the side of the hitter.
    chosen = hitter[None].masked_fill(~targets.hit_who[:, None], -torch.inf)
    missed = hitter.logsumexp(-1) - chosen.logsumexp(-1)  # H,F
    return dict(
        heatmap=mean(heat, targets.heat_weight),
        tte=mean(wrong, targets.until_weight),
        # Every shot counts the same, wherever the frames lie around it.
        hitter=mean(
            missed,
            targets.hit_times / targets.hit_times.sum(1, keepdim=True).clamp_min(1e-6),
        ),
    )


class AtContacts(NamedTuple):
    """The ball at each contact, as the flight before it and the one after it have it."""

    place: Tensor  # E,2,3
    velocity: Tensor  # E,2,3


def at_contacts(ball: Tensor, targets: Targets, drag: float) -> AtContacts:
    """Zeros where there is no flight on that side, see ``Targets.sides``."""
    line = torch.einsum("esvf,fc->esvc", targets.fit, ball)

    def bent(velocity: Tensor) -> Tensor:
        return line - targets.bend[..., None] * falling(velocity, drag)[:, :, None]

    # First as if it fell with the drag of its mean speed.
    place, velocity = bent(bent(line[:, :, 1])[:, :, 1]).unbind(2)
    return AtContacts(place, velocity)


def reach_loss(
    at: AtContacts, wrists: Tensor, targets: Targets, cfg: EventSettings
) -> tuple[Tensor, Tensor]:
    """The loss, and the mean distance of the nearer wrist for the log."""
    sides = targets.sides[targets.reach_at].float()[..., None]
    ball = (at.place[targets.reach_at] * sides).sum(1) / sides.sum(1).clamp_min(1)
    own = wrists[:, targets.reach_who]  # F,R,2,3
    hands = torch.einsum("rf,frhc->rhc", targets.reach_wrist, own)
    distance = torch.linalg.vector_norm(hands - ball[:, None], dim=-1)
    least, most = cfg.reach
    beyond = (least - distance).clamp_min(0) + (distance - most).clamp_min(0)
    # Where the hand is unknown, the one that is less out of reach.
    beyond = beyond.masked_fill(~targets.reach_hands, torch.inf).amin(-1)
    nearer = distance.masked_fill(~targets.reach_hands, torch.inf).amin(-1)
    weight = targets.reach_weight
    return mean(huber(beyond, cfg.reach_scale), weight), mean(nearer, weight).detach()


def physics_losses(
    ball: Tensor,
    truth: Tensor,
    at: AtContacts,
    targets: Targets,
    cfg: PhysicsSettings,
    drag: float,
) -> Terms:
    time, speeds = targets.seconds, []
    for lag, use in zip(cfg.lags, targets.move, strict=True):
        step = (time[lag:] - time[:-lag])[:, None]
        wrong = ((ball - truth)[lag:] - (ball - truth)[:-lag]) / step
        speeds.append(mean(huber(wrong, cfg.velocity_scale).mean(-1), use[:-lag]))

    w = cfg.stride
    before, now, after = ball[: -2 * w], ball[w:-w], ball[2 * w :]
    h0 = (time[w:-w] - time[: -2 * w])[:, None]
    h1 = (time[2 * w :] - time[w:-w])[:, None]
    # Of two steps of different length. With equal ones h: (after - before) / 2h, and
    # after - 2 now + before.
    speed = (h0**2 * (after - now) + h1**2 * (now - before)) / (h0 * h1 * (h0 + h1))
    curve = 2 * (h0 * (after - now) - h1 * (now - before)) / (h0 + h1)
    residual = curve - h0 * h1 * falling(speed, drag)
    dynamics = huber(residual, cfg.dynamics_scale).mean(-1)

    both = targets.sides.all(1)
    bounce = (both & (targets.kinds == BOUNCE)).float()
    down, up = at.velocity[..., 2].unbind(1)
    height = at.place[..., 2].mean(1) - cfg.radius
    least, most = cfg.restitution
    slow, fast = up + least * down, up + most * down  # both zero if it bounces so
    turn = slow.clamp_max(0) + fast.clamp_min(0)
    wrong_way = down.clamp_min(0) + (-up).clamp_min(0)
    bounced = (
        huber(height, cfg.height_scale)
        + huber(turn, cfg.bounce_scale)
        + huber(wrong_way, cfg.bounce_scale)
    )
    gap = huber(at.place[:, 0] - at.place[:, 1], cfg.contact_scale).mean(-1)
    below = (cfg.radius - cfg.floor_allowance - ball[:, 2]).clamp_min(0)
    return dict(
        velocity=torch.stack(speeds).mean(),
        dynamics=mean(dynamics, targets.bent[w:-w]),
        bounce=mean(bounced, bounce),
        contact=mean(gap, both.float()),
        floor=mean(below**2, targets.play),
    )
