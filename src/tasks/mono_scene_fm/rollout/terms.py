"""The losses of one prediction, each as it is and as it counts.

Those of the velocity, the projection, the forward kinematics, the contacts and the flight
are those of the earlier runs. The likelihood is new. Others come in where ``View.terms``
adds the likelihood: what they need of the teacher is made once for a view, and ``counted``
makes their rows for the log.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

from ..models.feedback import LimbFK
from ..models.state import Scene, Statistics
from ..selfcorrect.contacts import Known, Targets, of_view
from ..selfcorrect.geometry import joints
from ..selfcorrect.network import JOINTS, Events, present
from ..selfcorrect.objective import Clip, Shares, Teacher, clip_of, scene_loss
from ..training.data import Example
from .config import Config
from .geometry import on_image
from .uncertainty import Nll, bounded, nll

# For the log alone: a log variance within this share of its range from one end is there.
NEAR_LIMITS = 0.05


def counted(
    name: str, loss: Tensor, number: Tensor, weight: float
) -> dict[str, Tensor]:
    """A loss without a target is zero, adds nothing and has no gradient. ``number`` is
    that of its targets, which tells this from a perfect one."""
    return {
        name: loss,
        f"{name}_targets": number.float(),
        f"weighted_{name}": weight * loss,
    }


def bodies(fk: LimbFK, scene: Scene) -> Tensor:
    """[F,1+22P,3] in metres: the ball and then the joints of every player."""
    body = joints(fk, Scene(*(x[None] for x in scene)))[0]
    return torch.cat((scene.ball[:, None], body.flatten(1, 2)), 1)


class Truth(NamedTuple):
    """The teacher at the points that have a spread, for one scene."""

    place: Tensor  # F,J,3: u, v and the depth
    valid: Tensor  # F,J,2: its projection, and its depth

    @classmethod
    def of(cls, fk: LimbFK, clip: Clip, teacher: Teacher) -> Truth:
        place, near = on_image(clip.camera, bodies(fk, teacher.physical))
        # Without a pose the teacher may still have a position, which is that of joint 0.
        posed = teacher.weights.players[..., None].repeat(1, 1, JOINTS)
        posed[..., 0] = teacher.pelvis
        there = torch.cat((teacher.weights.ball[:, None], posed.flatten(1)), 1) > 0
        return cls(place, torch.stack((there & near, there), -1))


def spread_terms(
    cfg: Config, fk: LimbFK, clip: Clip, found: Scene, spread: Tensor, truth: Truth
) -> dict[str, Tensor]:
    """Of one estimate in metres, with its gradient, and of its log variances. An estimate
    far outside of the image has no projection, and its depth alone counts."""
    place, near = on_image(clip.camera, bodies(fk, found))
    valid = truth.valid & torch.stack((near, torch.ones_like(near)), -1)
    limits = cfg.log_variance

    def likely(points: slice) -> Nll:
        return nll(
            place[:, points],
            truth.place[:, points],
            spread[:, points],
            valid[:, points],
            pixels=cfg.nll_pixels,
            metres=cfg.nll_metres,
            limits=limits,
        )

    ball, body = likely(slice(0, 1)), likely(slice(1, None))
    together = likely(slice(None))
    terms: dict[str, Tensor] = {}
    for name, loss in (("ball", ball), ("joints", body)):
        terms |= {
            f"nll_image_{name}": loss.image,
            f"nll_depth_{name}": loss.depth,
            f"nll_image_{name}_points": loss.counts.image.float(),
            f"nll_depth_{name}_points": loss.counts.depth.float(),
        }
    apart = cfg.nll_mean == "ball_and_joints"
    whole = ball.total + body.total if apart else together.total
    points = torch.stack((*ball.counts, *body.counts)).sum()
    terms |= counted("nll", whole, points, cfg.nll_weight)
    return terms | spread_levels(bounded(spread.detach(), limits), valid, limits)


def spread_levels(
    logs: Tensor, valid: Tensor, limits: tuple[float, float]
) -> dict[str, Tensor]:
    """For the log: the mean log variance, and how many are at either end of the range."""
    low, high = limits
    edge = NEAR_LIMITS * (high - low)
    found = {}
    for part, which in (("ball", slice(0, 1)), ("joints", slice(1, None))):
        here, there = logs[:, which], valid[:, which]
        count = there.sum((0, 1)).clamp_min(1)
        rows = dict(
            log_variance=here,
            lowest_fraction=here < low + edge,
            highest_fraction=here > high - edge,
        )
        for name, row in rows.items():
            image, depth = ((row * there).sum((0, 1)) / count).unbind()
            found[f"{name}_image_{part}"] = image
            found[f"{name}_depth_{part}"] = depth
    return found


class Said(NamedTuple):
    """Of one prediction, what it has beside its velocity."""

    events: Events  # F,...
    spread: Tensor  # F,J,2


class View(NamedTuple):
    """What the losses need of a view, made once for all its predictions."""

    cfg: Config
    fk: LimbFK
    clip: Clip
    teacher: Teacher
    truth: Truth
    targets: Targets

    @classmethod
    def of(
        cls,
        cfg: Config,
        fk: LimbFK,
        example: Example,
        stats: Statistics,
        known: Known,
        device: torch.device,
    ) -> View:
        clip = clip_of(example, stats, device)
        teacher, who = Teacher.of(example, clip), present(clip.slots)
        return cls(
            cfg,
            fk,
            clip,
            teacher,
            Truth.of(fk, clip, teacher),
            of_view(known, example, who, cfg.events, cfg.physics, device),
        )

    def terms(
        self, velocity: tuple[Scene, Scene], clean: Scene, said: Said, time: float
    ) -> dict[str, Tensor]:
        """``velocity`` is the predicted one and the one that leads to the teacher, and
        ``clean`` the end of the path, all as the network has them."""
        cfg, fk, clip = self.cfg, self.fk, self.clip
        terms: dict[str, Tensor] = scene_loss(
            cfg,
            fk,
            clip,
            self.teacher,
            velocity,
            clean,
            Shares(reach=time, flight=time),
            said.events,
            self.targets,
        )
        more = spread_terms(
            cfg, fk, clip, clip.stats.decode(clean), said.spread, self.truth
        )
        terms["total"] = terms["total"] + sum(
            value for name, value in more.items() if name.startswith("weighted_")
        )
        return terms | more
