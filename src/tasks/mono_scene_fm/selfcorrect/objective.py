"""Two predictions at the same time and state, and the loss of both.

The first sees the video alone. Its estimate, detached there and nowhere else, is
projected and sometimes drawn, and the second prediction sees that too. An update averages
over several draws of time and noise from one view.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple, Protocol

import numpy as np
import torch
from torch import Tensor

from ..models.feedback import LimbFK
from ..models.state import Scene, Statistics
from ..models.transformer import PlayerSlots
from ..training.data import Example
from ..training.objective import fk_loss, masked_mse, projected_huber
from .config import Common, Config, ContactSettings, PhysicsSettings
from .contacts import Known, Targets, of_view
from .geometry import (
    Camera,
    PhysicalScene,
    Points,
    joints,
    nowhere,
    physical,
    points,
    values,
)
from .network import Events, SceneNetwork, Video, present
from .physics import (
    AtContacts,
    at_contacts,
    event_losses,
    physics_losses,
    reach_loss,
)
from .schedule import Draw, last_drawing

# Updates of views with this many times or more keep less for the backward pass. That
# changes the time and the memory, and no number. Without it, four drawings of 1,140
# times took 71 GB on an A100, beside which the encoder has to fit.
RECOMPUTE_FROM = 800
WRISTS = (20, 21)  # left and right, of the 22 joints


class Redraw(Protocol):
    """Draw one scene into the original frames and encode the result.

    ``frames`` are uint8 [F,448,768,3] on the device of the scene, and the features have
    the shape, windows and preprocessing of the stored ones. Nothing is differentiated.
    """

    def __call__(
        self, scene: PhysicalScene, camera: Camera, frames: Tensor, slots: PlayerSlots
    ) -> Tensor: ...


class Clip(NamedTuple):
    """One view on the device: the players on the court, in the order of their slots."""

    slots: PlayerSlots
    camera: Camera
    stats: Statistics
    features: Tensor


def on_court(scene: Scene, who: Sequence[int]) -> Scene:
    return Scene(scene.ball, scene.players[..., who, :], scene.static[..., who, :])


def clip_of(example: Example, stats: Statistics, device: torch.device) -> Clip:
    """The camera is for projections only. The network never gets its numbers."""
    slots = example.player_slots or (True, True, True, True)
    who = present(slots)

    def number(name: str) -> Tensor:
        value: np.ndarray = example.table[name]
        return torch.as_tensor(value, dtype=torch.float32, device=device)

    if not isinstance(example.features, Tensor):
        raise ValueError("Expected a single stream of video features")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    return Clip(
        slots,
        Camera(number("K"), number("R"), number("t").flatten()),
        Statistics(*(on_court(x, who).to(device) for x in (stats.mean, stats.std))),
        example.features.to(device, dtype),
    )


def noise(draws: int, frames: int, players: int, rng: torch.Generator) -> Scene:
    shapes = (draws, frames, 3), (draws, frames, players, 135), (draws, players, 11)
    return Scene(*(torch.randn(n, device=rng.device, generator=rng) for n in shapes))


def each(op: Callable[..., Tensor], *scenes: Scene) -> Scene:
    return Scene(*(op(*parts) for parts in zip(*scenes, strict=True)))


def along(s: Tensor, x: Tensor) -> Tensor:
    return s.view(-1, *[1] * (x.dim() - 1))


def estimate(state: Scene, velocity: Scene, s: Tensor) -> Scene:
    """The end of the path, if it went on like this."""
    return each(lambda x, v: x + (1 - along(s, x)) * v, state, velocity)


def take(scene: Scene, rows: Sequence[int]) -> Scene:
    return Scene(*(x[list(rows)] for x in scene))


class Teacher(NamedTuple):
    physical: Scene
    normal: Scene
    weights: Scene
    pelvis: Tensor

    @classmethod
    def of(cls, example: Example, clip: Clip) -> Teacher:
        device, who = clip.features.device, present(clip.slots)
        target = on_court(example.target(), who).to(device)
        weights = example.weights()
        return cls(
            target,
            clip.stats.normalize(target),
            Scene(weights.ball, weights.players[:, who], weights.static[who]).to(
                device
            ),
            example.pelvis_weight()[:, who].to(device),
        )


def weighted(terms: dict[str, Tensor], share: dict[str, float]) -> dict[str, Tensor]:
    """Every loss as it is and as it counts."""
    return terms | {f"weighted_{name}": terms[name] * share[name] for name in terms}


def with_total(terms: dict[str, Tensor], more: dict[str, Tensor]) -> dict[str, Tensor]:
    """``more`` losses, as they count, in the total of ``terms``."""
    total = terms["total"] + sum(
        value for name, value in more.items() if name.startswith("weighted_")
    )
    return terms | more | dict(total=total)


def event_terms(
    events: Events, targets: Targets, cfg: ContactSettings
) -> dict[str, Tensor]:
    """Of what the heads say about the contacts."""
    return weighted(
        event_losses(events, targets, cfg),
        dict(
            heatmap=cfg.event_weight,
            tte=cfg.event_weight * cfg.tte_weight,
            hitter=cfg.hitter_weight,
        ),
    )


def flight_terms(
    ball: Tensor,
    truth: Tensor,
    at: AtContacts,
    targets: Targets,
    cfg: PhysicsSettings,
    drag: float,
    s: float,
) -> dict[str, Tensor]:
    """Of the ball between the contacts. They ask for a plausible estimate, and early ones
    are blurred anyway, so they count less at an early flow time ``s``."""
    return weighted(
        physics_losses(ball, truth, at, targets, cfg, drag),
        dict(
            velocity=cfg.velocity_weight * s,
            dynamics=cfg.dynamics_weight * s,
            bounce=cfg.bounce_weight * s,
            contact=cfg.contact_weight * s,
            floor=cfg.floor_weight * s,
        ),
    )


def contact_terms(
    cfg: Config,
    fk: LimbFK,
    events: Events,
    targets: Targets,
    found: Scene,
    truth: Scene,
    s: float,
) -> dict[str, Tensor]:
    """What the conditions D and E add."""
    if cfg.events is None:
        raise ValueError("No settings for the contacts")
    drag = cfg.events.drag
    at = at_contacts(found.ball, targets, drag)
    body = joints(fk, Scene(*(x[None] for x in found)))[0]
    reach, distance = reach_loss(at, body[:, :, WRISTS], targets, cfg.events)
    terms = event_terms(events, targets, cfg.events)
    terms |= weighted(dict(reach=reach), dict(reach=cfg.events.reach_weight * s))
    if cfg.physics is not None:
        terms |= flight_terms(found.ball, truth.ball, at, targets, cfg.physics, drag, s)
    # The rows of the log begin with the losses as they are.
    plain = {k: v for k, v in terms.items() if not k.startswith("weighted_")}
    return plain | terms | dict(reach_m=distance)


def scene_terms(
    cfg: Common,
    fk: LimbFK,
    clip: Clip,
    teacher: Teacher,
    velocity: tuple[Scene, Scene],  # predicted, and that of the path
    found: Scene,
) -> dict[str, Tensor]:
    """What every training has, of one prediction that ends at ``found`` in metres. The
    parts and their weights are those of the earlier runs."""
    weights, pelvis = teacher.weights, teacher.pelvis
    terms: dict[str, Tensor] = masked_mse(
        *velocity,
        weights,
        pelvis=pelvis,
        loss="split",
        static_weight=cfg.static_weight,
    )
    truth = teacher.physical
    terms["fk"] = fk_loss(fk, found, truth, weights.players)
    for name, p, q, w in (
        ("ball", found.ball, truth.ball, weights.ball),
        ("pelvis", found.players[..., :3], truth.players[..., :3], pelvis),
    ):
        value, excluded = projected_huber(p, q, w, *clip.camera)
        terms[f"projection_{name}"] = value
        terms[f"excluded_{name}_fraction"] = excluded
    terms["total"] = (
        terms["total"]
        + cfg.fk_weight * terms["fk"]
        + cfg.projection_weight
        * (terms["projection_ball"] + terms["projection_pelvis"])
    )
    return terms


class Feedback(NamedTuple):
    geometry: Tensor
    redrawn: dict[int, Tensor]


def feedback(
    network: SceneNetwork,
    video: Video,
    now: Points,
    drawn: Points,
    times: list[float],
    pictures: dict[int, Tensor],
) -> Feedback:
    """What the network reads of its own estimates. Its layers here do learn."""
    return Feedback(
        network.geometry(values(now, drawn, times)),
        {i: network.drawn(video, new) for i, new in pictures.items()},
    )


class Losses(NamedTuple):
    total: Tensor
    first: list[dict[str, Tensor]]  # by draw
    second: dict[int, dict[str, Tensor]]  # by draw, where there was feedback
    counts: dict[str, float] | None  # of the targets behind the losses of the contacts
    ends: tuple[Scene, ...]  # the estimates that the losses are of, first and second


def losses(
    network: SceneNetwork,
    fk: LimbFK,
    example: Example,
    stats: Statistics,
    draws: Sequence[Draw],
    rng: torch.Generator,
    redraw: Redraw,
    frames: Tensor | None,
    known: Known | None = None,
    *,
    regularized: bool = True,
    recompute_from: int | None = None,
    mark: Callable[[str], None] = lambda part: None,
) -> Losses:
    """``frames`` are needed if a draw is redrawn, and ``known`` if the network has heads
    for the contacts. ``mark`` is told what has just ended. ``recompute_from`` frames on,
    a backward pass computes the blocks again: less memory, more time, the same values."""
    cfg, device = network.cfg, rng.device
    clip = clip_of(example, stats, device)
    teacher = Teacher.of(example, clip)
    if (cfg.events is None) != (known is None):
        raise ValueError("Contacts are needed with the heads for them, and only then")
    targets = None
    if cfg.events is not None and known is not None:
        who = present(clip.slots)
        targets = of_view(known, example, who, cfg.events, cfg.physics, device)
    eps = noise(len(draws), example.frames, teacher.normal.players.shape[1], rng)
    path = each(torch.sub, teacher.normal, eps)
    s = torch.tensor([d.s for d in draws], device=device)
    state = each(lambda e, v: e + along(s, e) * v, eps, path)
    again = [i for i, d in enumerate(draws) if d.kind != "alone"]
    cuda = device.type == "cuda"
    limit = RECOMPUTE_FROM if recompute_from is None else recompute_from
    recompute = torch.is_grad_enabled() and example.frames >= limit

    def autocast(cached: bool = True) -> torch.autocast:
        return torch.autocast(
            device.type, torch.bfloat16, enabled=cuda, cache_enabled=cached
        )

    with autocast():
        video = network.video(clip.features, recompute=recompute)
        first, said = network(
            state,
            s,
            video,
            clip.slots,
            kept=[d.first for d in draws] if regularized else None,
            recompute=recompute,
        )
    clean = estimate(state, first, s)
    mark("first")
    second = clean_again = said_again = None
    if again:
        seen = clip.stats.decode(take(clean, again))
        # The only place where the gradient of the first prediction ends.
        seen = Scene(*(x.detach() for x in seen))
        now = points(fk, clip.camera, seen)
        drawn = earlier_drawing(
            network, fk, clip, video, eps, path, [draws[i] for i in again], again, now
        )
        mark("history")
        pictures = {}
        for row, i in enumerate(again):
            if draws[i].kind == "redrawn":
                if frames is None:
                    raise ValueError("A drawing needs the frames of the video")
                scene = physical(Scene(*(x[row] for x in seen)))
                with torch.no_grad():
                    pictures[row] = redraw(scene, clip.camera, frames, clip.slots)
        mark("redraw")
        with autocast():
            found = feedback(
                network, video, now, drawn, [draws[i].s for i in again], pictures
            )
            second, said_again = network(
                take(state, again),
                s[again],
                video,
                clip.slots,
                geometry=found.geometry,
                redrawn=found.redrawn,
                undrawn=[
                    row for row, i in enumerate(again) if draws[i].kind == "undrawn"
                ],
                kept=[draws[i].second for i in again] if regularized else None,
                recompute=recompute,
            )
        clean_again = estimate(take(state, again), second, s[again])
        mark("second")

    def loss(
        velocity: Scene, ends: Scene, events: Events | None, row: int, i: int
    ) -> dict[str, Tensor]:
        pair = Scene(*(x[row] for x in velocity)), Scene(*(x[i] for x in path))
        end = clip.stats.decode(Scene(*(x[row] for x in ends)))
        terms = scene_terms(cfg, fk, clip, teacher, pair, end)
        if events is None or targets is None:
            return terms
        own, truth = Events(*(x[row] for x in events)), teacher.physical
        return with_total(
            terms, contact_terms(cfg, fk, own, targets, end, truth, draws[i].s)
        )

    alone = [loss(first, clean, said, i, i) for i in range(len(draws))]
    corrected = {}
    if second is not None and clean_again is not None:
        corrected = {
            i: loss(second, clean_again, said_again, row, i)
            for row, i in enumerate(again)
        }
    totals = []
    for i, terms in enumerate(alone):
        value = terms["total"]
        if i in corrected:
            w = cfg.first_weight
            value = w * value + (1 - w) * corrected[i]["total"]
        totals.append(value)
    mark("loss")
    counts = None if targets is None else targets.counts()
    ends = (clean,) if clean_again is None else (clean, clean_again)
    return Losses(torch.stack(totals).mean(), alone, corrected, counts, ends)


def earlier_drawing(
    network: SceneNetwork,
    fk: LimbFK,
    clip: Clip,
    video: Video,
    eps: Scene,
    path: Scene,
    draws: Sequence[Draw],
    rows: Sequence[int],
    now: Points,
) -> Points:
    """Which estimate the displacement of every draw starts from, as in the sampler.

    A drawing that was just made shows this very estimate, and one that a condition leaves
    out would show it. Else it showed the estimate of
    an earlier step, which is predicted here from the same noise, without any feedback
    and without a gradient. Before the first drawing there is none.
    """
    drawn = nowhere(now)
    times: dict[int, float] = {}
    for row, d in enumerate(draws):
        if d.kind in ("redrawn", "undrawn"):
            for part, new in zip(drawn, now, strict=True):
                part[row] = new[row]
        elif (began := last_drawing(d.s, network.cfg)) is not None:
            times[row] = began
    if not times:
        return drawn
    device = now.uv.device
    s = torch.tensor(list(times.values()), device=device)
    chosen = [rows[row] for row in times]
    state = each(
        lambda e, v: e + along(s, e) * v, take(eps, chosen), take(path, chosen)
    )
    # Never cache no-grad BF16 weights for the differentiated pass.
    with (
        torch.no_grad(),
        torch.autocast(
            device.type,
            torch.bfloat16,
            enabled=device.type == "cuda",
            cache_enabled=False,
        ),
    ):
        velocity = network(state, s, video, clip.slots).velocity
    old = points(fk, clip.camera, clip.stats.decode(estimate(state, velocity, s)))
    for part, new in zip(drawn, old, strict=True):
        part[list(times)] = new
    return drawn


def described(found: Losses) -> dict[str, Tensor]:
    """Means for the log. ``first_same`` is the first loss of the draws with a second."""
    result = {"total": found.total}
    for name, rows in (
        ("first", found.first),
        ("second", list(found.second.values())),
    ):
        for key in rows[0] if rows else ():
            result[f"{name}/{key}"] = torch.stack([r[key] for r in rows]).mean()
    if found.second:
        same = [found.first[i]["total"] for i in found.second]
        result["first_same/total"] = torch.stack(same).mean()
    return result
