"""Euler steps that see their own estimates again.

    x_hat  = x + (1 - s) v     the end of the path as step k sees it, k = 1 ... K
    x_next = x + v / K         with s = (k - 1) / K

Step k + 1 reads the projection of x_hat, and its drawing if step k was one to draw. Each
drawing starts from the original frames. Without any drawing (condition A, or ``visual``
turned off), the steps to draw still set where the displacements start.

What a step has read of a drawing changes x_hat at once, but only v / K of it gets into the
state. With ``written``, the state after such a step is the one between the first noise and
its x_hat, as if all steps had seen this end of the path:

    x_next = (1 - k / K) x_1 + k / K x_hat

Two others keep what a drawing gave until the next one is read. Neither changes a step
before the first drawing was read, or that step itself.

``carried``: a step that reads a drawing also runs without it, on the same state and the
same projected points. By how much the drawing has moved the ball and the pelvises is
added to what the later steps give out, and to the scene, until the next drawing is read.
It never gets into the state, a projection or a drawing, so the path stays as it was.

``held``: the drawing is not dropped after one step. The steps up to the next one read it
again, either with the projected points of the estimate in it, ``"drawn"``, as if it had
just been made, or with those of the last estimate and their displacements, ``"moving"``.
Training has pairs like the first ones, and none like the second ones.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from typing import Literal, NamedTuple

import torch
from torch import Tensor

from ..models.feedback import LimbFK
from ..models.state import Scene
from .geometry import Points, nowhere, physical, points
from .network import Events, SceneNetwork
from .objective import (
    Clip,
    Feedback,
    Redraw,
    each,
    estimate,
    feedback,
    noise,
)

Held = Literal["drawn", "moving"]


class Step(NamedTuple):
    """What a step read and did, for the record."""

    number: int
    s: float
    projected: bool
    redrawn: bool
    draws: bool


class Sample(NamedTuple):
    scene: Scene  # in metres, one more than the last of ``estimates``: x_1 itself
    estimates: list[Scene]  # x_hat of every step, in metres, on the CPU
    steps: list[Step]
    calls: Counter[str]
    events: Events | None  # of the last step, on the CPU. They change no scene
    # With ``carried``: the estimates and the scene without what was added to them.
    before: tuple[Scene, ...] = ()


class Moved(NamedTuple):
    """By how much a drawing has moved an estimate, in metres."""

    ball: Tensor
    pelvis: Tensor

    @classmethod
    def by(cls, read: Scene, unread: Scene) -> Moved:
        return cls(read.ball - unread.ball, (read.players - unread.players)[..., :3])

    def added(self, scene: Scene) -> Scene:
        players = scene.players.clone()
        players[..., :3] += self.pelvis
        return Scene(scene.ball + self.ball, players, scene.static)


def between(noise: Scene, end: Scene, s: float) -> Scene:
    """The state at the time ``s`` of the straight path from one to the other."""
    return each(lambda a, b: (1 - s) * a + s * b, noise, end)


def on_cpu(scenes: Scene) -> Scene:
    """The only one of them."""
    return Scene(*(x[0].cpu() for x in scenes))


def sample(
    network: SceneNetwork,
    fk: LimbFK,
    clip: Clip,
    frames: int,
    seed: int,
    steps: int,
    drawing: Sequence[int],
    redraw: Redraw | None,
    film: Callable[[], Tensor] | None = None,
    *,
    visual: bool = True,
    starts: Sequence[int] = (),
    written: bool = False,
    carried: bool = False,
    held: Held | None = None,
) -> Sample:
    """``drawing`` are step numbers, see ``schedule.drawing_steps``. The displacements
    start there, and also at ``starts``, where nothing is drawn. With ``written``, the
    steps after those in ``drawing`` write their estimate into the state. ``carried`` and
    ``held`` are for drawings that are made, and not for both ways at once.

    ``film`` gives the original frames, and is asked only if something is drawn. With
    ``visual`` off, a network that has learned from drawings gets none.
    """
    visual = visual and network.cfg.visual
    if any(not 1 <= k < steps for k in (*drawing, *starts)):
        raise ValueError("Only steps before the last one can be drawn")
    if visual and drawing and (redraw is None or film is None):
        raise ValueError("Drawing needs a renderer and the frames")
    if (carried or held) and not (visual and drawing):
        raise ValueError("Nothing is drawn that could be carried or held")
    if carried and held:
        raise ValueError("A drawing is either carried or held")
    device = clip.features.device
    cfg = network.cfg
    rng = torch.Generator(device=device).manual_seed(seed)
    estimates, before, record = [], [], []
    calls: Counter[str] = Counter()
    autocast = torch.autocast(
        device.type, torch.bfloat16, enabled=device.type == "cuda"
    )
    with torch.no_grad():
        first = state = noise(1, frames, clip.stats.mean.players.shape[0], rng)
        with autocast:
            video = network.video(clip.features)
        pictures = film() if visual and drawing and film is not None else None
        now: Points | None = None
        drawn: Points | None = None
        # Of the step before, if it was drawn, or of the last drawing if it is held.
        picture: Tensor | None = None
        moved: Moved | None = None
        for k in range(1, steps + 1):
            s = (k - 1) / steps
            with autocast:
                found: Feedback | None = None
                if now is not None:
                    start = nowhere(now) if drawn is None else drawn
                    found = feedback(
                        network,
                        video,
                        start if held == "drawn" and picture is not None else now,
                        start,
                        [s],
                        {} if picture is None else {0: picture},
                    )
                times = torch.tensor([s], device=device)
                velocity, said = network(
                    state,
                    times,
                    video,
                    clip.slots,
                    geometry=None if found is None else found.geometry,
                    redrawn=None if found is None else found.redrawn,
                )
            record.append(
                Step(
                    k, s, now is not None, picture is not None, visual and k in drawing
                )
            )
            calls["network"] += 1
            calls["video attention"] += cfg.layers
            calls["drawing attention"] += len(cfg.redraw_layers) * (picture is not None)
            ahead = estimate(state, velocity, times)
            seen = clip.stats.decode(ahead)
            if carried:
                before.append(on_cpu(seen))
            if carried and picture is not None:
                assert found is not None
                with autocast:
                    blind, _ = network(
                        state, times, video, clip.slots, geometry=found.geometry
                    )
                calls["network"] += 1
                calls["video attention"] += cfg.layers
                unread = clip.stats.decode(estimate(state, blind, times))
                moved = Moved.by(seen, unread)
                estimates.append(on_cpu(seen))  # It has read the drawing itself.
            else:
                estimates.append(on_cpu(seen if moved is None else moved.added(seen)))
            if held is None:
                picture = None
            if k < steps:
                now = points(fk, clip.camera, seen)
                calls["projection"] += 1
            if k in drawing or k in starts:
                drawn = now
            if visual and k in drawing:
                assert redraw is not None and pictures is not None
                scene = physical(Scene(*(x[0] for x in seen)))
                picture = redraw(scene, clip.camera, pictures, clip.slots)
                calls["drawing"] += 1
            if written and k - 1 in drawing:
                state = between(first, ahead, k / steps)
                calls["written"] += 1
            else:
                state = each(lambda x, v: x + v / steps, state, velocity)
        end = clip.stats.decode(state)
        if carried:
            assert moved is not None
            before.append(on_cpu(end))
            end = moved.added(end)
    scene = on_cpu(end)
    if not all(x.isfinite().all() for x in scene):
        raise FloatingPointError("Non-finite generated state")
    events = None if said is None else Events(*(x[0].cpu() for x in said))
    return Sample(scene, estimates, record, calls, events, tuple(before))


def in_slots(scene: Scene, who: Sequence[int], empty: Scene) -> Scene:
    """Back to four players. An empty slot gets ``empty``, and nothing scores it."""
    players = empty.players.expand(len(scene.ball), -1, -1).clone()
    static = empty.static.clone()
    players[:, list(who)] = scene.players
    static[list(who)] = scene.static
    return Scene(scene.ball, players, static)
