"""The losses of one prediction, each as it is and as it counts.

Those of the velocity, the projection, the forward kinematics, the contacts and the flight
are those of the earlier runs. The likelihood, the states of the feet, the motion of the
players and the distance at a shot are new. What they need of the teacher is made once for
a view.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn

from ..models.feedback import LimbFK
from ..models.state import Scene, Statistics
from ..selfcorrect.contacts import Targets, of_view
from ..selfcorrect.geometry import joints
from ..selfcorrect.network import JOINTS, Events, present
from ..selfcorrect.objective import (
    WRISTS,
    Clip,
    Teacher,
    clip_of,
    event_terms,
    flight_terms,
    scene_terms,
    with_total,
)
from ..selfcorrect.physics import at_contacts
from ..training.data import Example
from .config import Config
from .geometry import on_image
from .motion import (
    PlayerTargets,
    ReachTargets,
    foot_state_loss,
    player_losses,
    player_targets,
    reach_loss,
    reach_targets,
)
from .tables import Tables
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


def points_of(scene: Scene, body: Tensor) -> Tensor:
    """[F,1+22P,3] in metres: the ball and then the joints [F,P,22,3] of every player."""
    return torch.cat((scene.ball[:, None], body.flatten(1, 2)), 1)


class Truth(NamedTuple):
    """The teacher at the points that have a spread, for one scene."""

    place: Tensor  # F,J,3: u, v and the depth
    valid: Tensor  # F,J,2: its projection, and its depth

    @classmethod
    def of(cls, clip: Clip, teacher: Teacher, body: Tensor) -> Truth:
        place, near = on_image(clip.camera, points_of(teacher.physical, body))
        # Without a pose the teacher may still have a position, which is that of joint 0.
        posed = teacher.weights.players[..., None].repeat(1, 1, JOINTS)
        posed[..., 0] = teacher.pelvis
        there = torch.cat((teacher.weights.ball[:, None], posed.flatten(1)), 1) > 0
        return cls(place, torch.stack((there & near, there), -1))


def placed(clip: Clip, found: Tensor, truth: Truth) -> tuple[Tensor, Tensor]:
    """Where the points of an estimate in metres are, as ``Truth`` has them. What is far
    outside of the image has no projection, and its depth alone is valid."""
    place, near = on_image(clip.camera, found)
    return place, truth.valid & torch.stack((near, torch.ones_like(near)), -1)


def spread_terms(
    cfg: Config, clip: Clip, found: Tensor, spread: Tensor, truth: Truth
) -> dict[str, Tensor]:
    """Of the points of one estimate in metres, with their gradient, and of their log
    variances."""
    place, valid = placed(clip, found, truth)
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
    points = torch.stack((*together.counts,)).sum()
    terms |= counted("nll", together.total, points, cfg.nll_weight)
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
    feet: Tensor  # F,P,2,3


class View(NamedTuple):
    """What the losses need of a view, made once for all its predictions."""

    cfg: Config
    fk: LimbFK
    soles: nn.Module
    clip: Clip
    teacher: Teacher
    truth: Truth
    targets: Targets
    players: PlayerTargets
    reach: ReachTargets

    @classmethod
    def of(
        cls,
        cfg: Config,
        fk: LimbFK,
        tables: Tables,
        example: Example,
        stats: Statistics,
        device: torch.device,
    ) -> View:
        clip, known = clip_of(example, stats, device), tables.of(example)
        teacher, who = Teacher.of(example, clip), present(clip.slots)
        true, weights = teacher.physical, teacher.weights
        targets = of_view(known.contacts, example, who, cfg.events, cfg.physics, device)
        body = joints(fk, Scene(*(x[None] for x in true)))[0]
        return cls(
            cfg,
            fk,
            tables.soles,
            clip,
            teacher,
            Truth.of(clip, teacher, body),
            targets,
            player_targets(
                true, weights.players, teacher.pelvis, targets.seconds, known.feet, who
            ),
            reach_targets(
                example,
                known.contacts,
                targets,
                at_contacts(true.ball, targets, cfg.events.drag),
                body[:, :, WRISTS],
                who,
                cfg.players,
            ),
        )

    def counts(self) -> dict[str, float]:
        """Of the targets that are the same for every prediction."""
        found: dict[str, float] = self.targets.counts()
        return found | dict(
            reaches_by_distance=float(self.reach.measured.sum()),
            reaches_by_band=float((~self.reach.measured).sum()),
            reaches_left_out=float(self.reach.left_out),
            frames_without_motion=float(self.players.irregular),
        )

    def terms(
        self, velocity: tuple[Scene, Scene], clean: Scene, said: Said, time: float
    ) -> dict[str, Tensor]:
        """``velocity`` is the predicted one and the one that leads to the teacher, and
        ``clean`` the end of the path, all as the network has them.

        What asks for a plausible estimate counts ``time``: early ones are blurred anyway.
        """
        cfg, fk, clip, drag = self.cfg, self.fk, self.clip, self.cfg.events.drag
        found, truth = clip.stats.decode(clean), self.teacher.physical
        terms: dict[str, Tensor] = scene_terms(
            cfg, fk, clip, self.teacher, velocity, found
        )
        body = joints(fk, Scene(*(x[None] for x in found)))[0]
        at = at_contacts(found.ball, self.targets, drag)
        more: dict[str, Tensor] = event_terms(said.events, self.targets, cfg.events)
        more |= flight_terms(
            found.ball, truth.ball, at, self.targets, cfg.physics, drag, time
        )
        more |= spread_terms(cfg, clip, points_of(found, body), said.spread, self.truth)
        state = foot_state_loss(said.feet, self.players.states)
        weight = cfg.feet.state_weight
        more |= counted("foot_state", state.value, state.number, weight)
        reach = reach_loss(
            at,
            body[:, :, WRISTS],
            self.reach,
            band=cfg.events.reach,
            delta=cfg.players.reach_delta,
        )
        weight = cfg.events.reach_weight * time
        more |= counted("reach", reach.value, reach.number, weight)
        more["reach_m"] = reach.metres
        moving = player_losses(found, self.soles(found), self.players, cfg.players)
        for name, loss in moving.items():
            weight = getattr(cfg.player_weights, name) * time
            more |= counted(f"player_{name}", loss.value, loss.number, weight)
        whole: dict[str, Tensor] = with_total(terms, more)
        return whole
