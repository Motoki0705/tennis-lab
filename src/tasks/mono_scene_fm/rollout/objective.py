"""What an update learns from: single steps, and two steps behind a prediction that has no
loss, each of them on the estimate of the step before it.

    quiet   predictions without a gradient: the estimates that some draws read, and the
            heads of the rollouts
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
from .schedule import Draw, flow_time, scored
from .uncertainty import Nll, bounded, nll

Group = TypeVar("Group", Scene, Points, Events)
# For the log alone: a log variance beyond this share of its largest one counts as there.
NEAR_LIMITS = 0.95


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


def joined(groups: Sequence[Group]) -> Group:
    return type(groups[0])(*map(torch.cat, zip(*groups, strict=True)))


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

    @classmethod
    def joined(cls, parts: Sequence[Ends]) -> Ends:
        return cls(
            joined([x.normal for x in parts]),
            joined([x.metres for x in parts]),
            joined([x.points for x in parts]),
            torch.cat([x.spread for x in parts]),
            joined([x.events for x in parts]),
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
    with torch.no_grad():
        logs, count = bounded(spread, limits), valid.sum((0, 1)).clamp_min(1)
        level = (logs * valid).sum((0, 1)) / count
        ended = ((logs.abs() > NEAR_LIMITS * limits[1]) & valid).sum((0, 1)) / count
    for i, name in enumerate(("image", "depth")):
        terms[f"log_variance_{name}"] = level[i]
        terms[f"at_limits_{name}_fraction"] = ended[i]
    return terms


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

    def quiet(steps: Mapping[int, int], read: Ends | None) -> dict[int, Ends]:
        """By draw, from its state on the path to the teacher at this step."""
        rows, seen = list(steps), None
        if read is not None:
            start = nowhere(read.points)
            seen = history(range(len(rows)), read.points, start, read.spread)
        s = passes.times(list(steps.values()))
        with torch.no_grad():
            state = mixed(take(eps, rows), take(taught, rows), s)
            found = passes.ends(*passes(state, list(steps.values()), seen))
        return {i: found.of([row]) for row, i in enumerate(rows)}

    # First what nobody has to wait for: estimates for a draw that reads one, and heads.
    begin = {}
    for i, d in enumerate(draws):
        if d.history:
            same = d.kind == "basic" and cfg.basic_history_from == "same"
            begin[i] = d.step if same else d.step - 1
        elif d.kind == "rollout":
            begin[i] = d.step
    before = quiet(begin, None) if begin else {}
    aware = {
        i: d.step for i, d in enumerate(draws) if d.kind == "rollout" and d.history
    }
    if aware:
        before |= quiet(aware, Ends.joined([before[i] for i in aware]))
    mark("quiet")
    pictures = {
        i: before[i].drawn(0, redraw, clip, frames)
        for i, d in enumerate(draws)
        if d.visual
    }
    mark("redraw")

    heads = [i for i, d in enumerate(draws) if d.kind == "rollout"]
    steps = [scored(d, cfg)[0] for d in draws]
    end = Scene(*(x.clone() for x in taught))
    for i in heads:
        for x, seen_end in zip(end, before[i].normal, strict=True):
            x[i] = seen_end[0]
    s = passes.times(steps)
    state = mixed(eps, end, s)
    read = None
    rows = sorted(before)
    if rows:
        held = Ends.joined([before[i] for i in rows])
        start = nowhere(held.points)
        for row, i in enumerate(rows):
            if i in heads:  # The displacements begin there, drawn or not.
                for x, new in zip(start, held.points, strict=True):
                    x[row] = new[row]
        read = history(rows, held.points, start, held.spread)
    kept = dropping("main", range(len(draws)), 0)
    first, clean = passes(state, steps, read, pictures, kept)
    mark("main")

    def loss(
        found: Prediction, clean: Scene, state: Scene, row: int, i: int, number: int
    ) -> Scored:
        every = scored(draws[i], cfg)
        time = flow_time(every[number], cfg)
        one = [row]
        corrected = correcting(
            take(state, one), take(taught, [i]), passes.times([every[number]])
        )
        ahead = Scene(*(x[row] for x in clean))
        terms: dict[str, Tensor] = scene_loss(
            cfg,
            fk,
            clip,
            teacher,
            (
                Scene(*(x[row] for x in found.velocity)),
                Scene(*(x[0] for x in corrected)),
            ),
            ahead,
            Shares(reach=time, flight=2 * time**2),
            Events(*(x[row] for x in found.events)),
            targets,
        )
        metres = clip.stats.decode(ahead)
        terms |= spread_terms(cfg, fk, clip, metres, found.spread[row], truth)
        terms["total"] = terms["total"] + terms["weighted_nll"]
        return Scored(draws[i], every[number], 1 / len(every), terms)

    found = [loss(first, clean, state, i, i, 0) for i in range(len(draws))]
    if later := [i for i in heads if len(scored(draws[i], cfg)) == 2]:
        state = stepped(take(state, later), take(first.velocity, later), cfg.steps)
        seen = passes.ends(first, clean).of(later)
        start = joined([before[i].points for i in later])
        read = history(range(len(later)), seen.points, start, seen.spread)
        kept = dropping("last", later, 1)
        second, clean = passes(
            state, [scored(draws[i], cfg)[1] for i in later], read, None, kept
        )
        mark("last")
        found += [loss(second, clean, state, row, i, 1) for row, i in enumerate(later)]
    total = torch.stack([x.weight * x.terms["total"] for x in found]).sum() / len(draws)
    mark("loss")
    return Losses(total, found, targets.counts(), dict(passes.calls))


def described(found: Losses) -> dict[str, Tensor]:
    """Means for the log: of every kind of draw, and of each step of the rollouts."""
    groups: dict[str, list[dict[str, Tensor]]] = {}
    for x in found.scored:
        behind = x.step - x.draw.step  # the head
        name = f"rollout_{behind}" if x.draw.kind == "rollout" else x.draw.kind
        groups.setdefault(name, []).append(x.terms)
    return {"total": found.total} | {
        f"{name}/{key}": torch.stack([terms[key] for terms in rows]).mean()
        for name, rows in groups.items()
        for key in rows[0]
    }
