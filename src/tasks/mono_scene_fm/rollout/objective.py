"""What an update learns from: single steps, and two steps behind a prediction that has no
loss, each of them on the estimate of the step before it.

    quiet   predictions without a gradient, from the video alone: the estimates that some
            single steps read, and the heads of the rollouts
    main    for every draw one prediction with a loss
    last    the second one of the rollouts

Between two predictions nothing has a gradient, neither the state nor what is read of the
estimate. What reads it does learn.

The first step of a rollout begins at the noise of its draw, mixed with the end that the
head has seen. The second one is the step of Euler that the sampler makes.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from hashlib import sha256
from typing import NamedTuple, Protocol, TypeVar

import torch
from torch import Tensor

from ..models.feedback import LimbFK
from ..models.state import Scene, Statistics
from ..models.transformer import PlayerSlots
from ..redraw.marks import Marks
from ..selfcorrect.contacts import Known, of_view
from ..selfcorrect.geometry import (
    Camera,
    PhysicalScene,
    Points,
    joints,
    nowhere,
    physical,
    points,
)
from ..selfcorrect.network import JOINTS, Events, Kept, present
from ..selfcorrect.objective import (
    RECOMPUTE_FROM,
    Clip,
    Shares,
    Teacher,
    along,
    clip_of,
    each,
    estimate,
    noise,
    scene_loss,
    take,
)
from ..training.data import Example
from .config import Config
from .geometry import History, history, on_image
from .network import Prediction, SceneNetwork
from .schedule import Draw, flow_time, role, scored
from .uncertainty import Nll, bounded, nll

Group = TypeVar("Group", Scene, Points, Events)
# For the log alone: a log variance within this share of its range from one end is there.
NEAR_LIMITS = 0.05


class Redraw(Protocol):
    """As ``selfcorrect.objective.Redraw``, with the contacts."""

    def __call__(
        self,
        scene: PhysicalScene,
        camera: Camera,
        frames: Tensor,
        slots: PlayerSlots,
        marks: Marks,
    ) -> Tensor: ...


def rows_of(group: Group, rows: Sequence[int]) -> Group:
    return type(group)(*(x[list(rows)] for x in group))


class Ends(NamedTuple):
    """The ends of N paths as a prediction sees them. Nothing here has a gradient."""

    normal: Scene  # as the network has it, N,...
    metres: Scene
    points: Points
    spread: Tensor  # N,F,J,2, within the limits
    events: Events

    def of(self, rows: Sequence[int]) -> Ends:
        return Ends(
            rows_of(self.normal, rows),
            rows_of(self.metres, rows),
            rows_of(self.points, rows),
            self.spread[list(rows)],
            rows_of(self.events, rows),
        )

    def drawn(
        self, row: int, redraw: Redraw, clip: Clip, frames: Tensor | None
    ) -> Tensor:
        """The features of one of them, drawn into the video."""
        if frames is None:
            raise ValueError("A drawing needs the frames of the video")
        scene = physical(Scene(*(x[row] for x in self.metres)))
        marks = Marks.of(self.events.logits[row], self.events.hitter[row])
        with torch.no_grad():
            return redraw(scene, clip.camera, frames, clip.slots, marks)


def mixed(eps: Scene, end: Scene, s: Tensor) -> Scene:
    """The state at the time ``s`` of every straight path from its noise to its end."""
    return each(lambda a, b: (1 - along(s, a)) * a + along(s, a) * b, eps, end)


def correcting(state: Scene, end: Scene, s: Tensor) -> Scene:
    """The velocity that leads from the ``state`` itself to the end, wherever it is."""
    return each(lambda x, b: (b - x) / (1 - along(s, x)), state, end)


def stepped(state: Scene, velocity: Scene, steps: int) -> Scene:
    """One step of Euler, without a gradient."""
    return each(lambda x, v: (x + v / steps).detach(), state, velocity)


class Passes:
    """The network on one clip, for an update or for the sampler. Its video is read once.

    What runs without a gradient is as in the sampler, also within an update.
    """

    def __init__(
        self,
        network: SceneNetwork,
        fk: LimbFK,
        clip: Clip,
        *,
        recompute: bool = False,
    ):
        self.network, self.fk, self.clip = network, fk, clip
        # States that were predicted, by what for, and the passes that they took.
        self.calls: Counter[str] = Counter()
        self.recompute = recompute
        with self.autocast():
            self.video = network.video(clip.features, recompute=recompute)

    def autocast(self) -> torch.autocast:
        device = self.clip.features.device.type
        return torch.autocast(
            device,
            torch.bfloat16,
            enabled=device == "cuda",
            # Never cache no-grad BF16 weights for the differentiated pass.
            cache_enabled=torch.is_grad_enabled(),
        )

    def times(self, steps: Sequence[int]) -> Tensor:
        cfg, device = self.network.cfg, self.clip.features.device
        return torch.tensor([flow_time(t, cfg) for t in steps], device=device)

    def __call__(
        self,
        state: Scene,
        steps: Sequence[int],
        read: History | None,
        pictures: Mapping[int, Tensor] | None = None,
        kept: Sequence[Kept] | None = None,
    ) -> tuple[Prediction, Scene]:
        """And the ends of the paths, as the network has them. ``pictures`` are by scene,
        what ``Ends.drawn`` has given."""
        s, network = self.times(steps), self.network
        with self.autocast():
            found = network(
                state,
                s,
                self.video,
                self.clip.slots,
                history=read,
                redrawn={
                    i: network.drawn(self.video, x) for i, x in (pictures or {}).items()
                },
                kept=kept,
                recompute=self.recompute and torch.is_grad_enabled(),
            )
        what = "with_gradient" if torch.is_grad_enabled() else "without_gradient"
        self.calls[what] += len(steps)
        self.calls["passes"] += 1
        return found, estimate(state, found.velocity, s)

    def ends(self, prediction: Prediction, clean: Scene) -> Ends:
        """What the next step may read of it."""
        normal = Scene(*(x.detach() for x in clean))
        metres = self.clip.stats.decode(normal)
        return Ends(
            normal,
            metres,
            points(self.fk, self.clip.camera, metres),
            bounded(prediction.spread.detach(), self.network.cfg.log_variance),
            Events(*(x.detach() for x in prediction.events)),
        )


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
    terms["nll"] = ball.total + body.total if apart else together.total
    terms["weighted_nll"] = cfg.nll_weight * terms["nll"]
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


class Scored(NamedTuple):
    """The loss of one prediction."""

    draw: Draw
    step: int
    weight: float  # within its draw
    terms: dict[str, Tensor]


class Losses(NamedTuple):
    total: Tensor
    scored: list[Scored]
    counts: dict[str, float]  # of the targets behind the losses of the contacts
    calls: dict[str, int]  # see ``Passes``


def seed_of(cfg: Config, key: str, part: str) -> int:
    """Dropout has numbers of its own in every pass of every update. So the draws of an
    update change neither those of another one nor those of its main pass."""
    text = f"{cfg.draws_of}:{cfg.seed}:{key}:dropout:{part}"
    return int.from_bytes(sha256(text.encode()).digest()[:7], "little")


def losses(
    network: SceneNetwork,
    fk: LimbFK,
    example: Example,
    stats: Statistics,
    draws: Sequence[Draw],
    rng: torch.Generator,
    redraw: Redraw,
    frames: Tensor | None,
    known: Known,
    *,
    key: str | None,
    recompute_from: int = RECOMPUTE_FROM,
    mark: Callable[[str], None] = lambda part: None,
) -> Losses:
    """``frames`` are needed if an estimate is drawn. With the ``key`` of an update,
    dropout and stochastic depth are on, in all predictions that have a loss.

    ``mark`` is told what has just ended. From ``recompute_from`` frames on, a backward
    pass computes the blocks again: less memory, more time, the same values."""
    cfg, device = network.cfg, rng.device
    clip = clip_of(example, stats, device)
    teacher, who = Teacher.of(example, clip), present(clip.slots)
    truth = Truth.of(fk, clip, teacher)
    targets = of_view(known, example, who, cfg.events, cfg.physics, device)
    eps = noise(len(draws), example.frames, len(who), rng)
    taught = each(lambda x: x.expand(len(draws), *x.shape), teacher.normal)
    recompute = torch.is_grad_enabled() and example.frames >= recompute_from
    passes = Passes(network, fk, clip, recompute=recompute)

    def dropping(part: str, rows: Sequence[int], number: int) -> list[Kept] | None:
        if key is None:
            return None
        torch.manual_seed(seed_of(cfg, key, part))
        return [draws[i].kept[number] for i in rows]

    # What comes before a state, from the video alone: the step before a single one, and
    # the head of a rollout. ``row`` finds the estimate of a draw among them.
    heads = [i for i, d in enumerate(draws) if d.kind == "rollout"]
    begin = {
        i: d.step - d.history
        for i, d in enumerate(draws)
        if d.history or d.kind == "rollout"
    }
    row = {i: number for number, i in enumerate(begin)}
    quiet, read = None, None
    if begin:
        at = list(begin.values())
        with torch.no_grad():
            state = mixed(
                take(eps, list(row)), take(taught, list(row)), passes.times(at)
            )
            quiet = passes.ends(*passes(state, at, None))
    mark("quiet")
    pictures = {
        i: quiet.drawn(row[i], redraw, clip, frames)
        for i, d in enumerate(draws)
        if d.visual and quiet is not None
    }
    mark("redraw")

    steps = [scored(d, cfg)[0] for d in draws]
    end = Scene(*(x.clone() for x in taught))
    if quiet is not None:
        start = nowhere(quiet.points)
        for i in heads:
            for x, seen in zip(end, quiet.normal, strict=True):
                x[i] = seen[row[i]]
            # The displacements begin there, drawn or not.
            for x, seen in zip(start, quiet.points, strict=True):
                x[row[i]] = seen[row[i]]
        read = history(list(row), quiet.points, start, quiet.spread)
    state = mixed(eps, end, passes.times(steps))
    kept = dropping("main", range(len(draws)), 0)
    first, clean = passes(state, steps, read, pictures, kept)
    mark("main")

    def loss(
        found: Prediction, clean: Scene, state: Scene, k: int, i: int, number: int
    ) -> Scored:
        """Of row ``k`` of a pass, which is the step ``number`` of the draw ``i``."""
        every = scored(draws[i], cfg)
        time = flow_time(every[number], cfg)
        corrected = correcting(
            take(state, [k]), take(taught, [i]), passes.times([every[number]])
        )
        ahead = Scene(*(x[k] for x in clean))
        terms: dict[str, Tensor] = scene_loss(
            cfg,
            fk,
            clip,
            teacher,
            (
                Scene(*(x[k] for x in found.velocity)),
                Scene(*(x[0] for x in corrected)),
            ),
            ahead,
            Shares(reach=time, flight=time),
            Events(*(x[k] for x in found.events)),
            targets,
        )
        metres = clip.stats.decode(ahead)
        terms |= spread_terms(cfg, fk, clip, metres, found.spread[k], truth)
        terms["total"] = terms["total"] + terms["weighted_nll"]
        return Scored(draws[i], every[number], 1 / len(every), terms)

    found = [loss(first, clean, state, i, i, 0) for i in range(len(draws))]
    later = [i for i in heads if len(scored(draws[i], cfg)) == 2]
    if later and quiet is not None:
        state = stepped(take(state, later), take(first.velocity, later), cfg.steps)
        now = passes.ends(first, clean).of(later)
        start = rows_of(quiet.points, [row[i] for i in later])
        read = history(range(len(later)), now.points, start, now.spread)
        steps = [scored(draws[i], cfg)[1] for i in later]
        kept = dropping("last", later, 1)
        second, clean = passes(state, steps, read, None, kept)
        mark("last")
        found += [loss(second, clean, state, k, i, 1) for k, i in enumerate(later)]
    total = torch.stack([x.weight * x.terms["total"] for x in found]).sum() / len(draws)
    mark("loss")
    return Losses(total, found, targets.counts(), dict(passes.calls))


def described(found: Losses) -> dict[str, Tensor]:
    """Means for the log, by what the predictions have begun with, see ``role``."""
    groups: dict[str, list[dict[str, Tensor]]] = {}
    for x in found.scored:
        groups.setdefault(role(x.draw, x.step), []).append(x.terms)
    return {"total": found.total} | {
        f"{name}/{key}": torch.stack([terms[key] for terms in rows]).mean()
        for name, rows in groups.items()
        for key in rows[0]
    }
