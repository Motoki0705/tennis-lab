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
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from typing import NamedTuple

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


def between(noise: Scene, end: Scene, s: float) -> Scene:
    """The state at the time ``s`` of the straight path from one to the other."""
    return each(lambda a, b: (1 - s) * a + s * b, noise, end)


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
) -> Sample:
    """``drawing`` are step numbers, see ``schedule.drawing_steps``. The displacements
    start there, and also at ``starts``, where nothing is drawn. With ``written``, the
    steps after those in ``drawing`` write their estimate into the state.

    ``film`` gives the original frames, and is asked only if something is drawn. With
    ``visual`` off, a network that has learned from drawings gets none.
    """
    visual = visual and network.cfg.visual
    if any(not 1 <= k < steps for k in (*drawing, *starts)):
        raise ValueError("Only steps before the last one can be drawn")
    if visual and drawing and (redraw is None or film is None):
        raise ValueError("Drawing needs a renderer and the frames")
    device = clip.features.device
    cfg = network.cfg
    rng = torch.Generator(device=device).manual_seed(seed)
    estimates, record = [], []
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
        picture: Tensor | None = None  # of the step before, if it was drawn
        for k in range(1, steps + 1):
            s = (k - 1) / steps
            with autocast:
                found: Feedback | None = None
                if now is not None:
                    found = feedback(
                        network,
                        video,
                        now,
                        nowhere(now) if drawn is None else drawn,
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
            estimates.append(Scene(*(x[0].cpu() for x in seen)))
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
    scene = Scene(*(x[0].cpu() for x in end))
    if not all(x.isfinite().all() for x in scene):
        raise FloatingPointError("Non-finite generated state")
    events = None if said is None else Events(*(x[0].cpu() for x in said))
    return Sample(scene, estimates, record, calls, events)


def in_slots(scene: Scene, who: Sequence[int], empty: Scene) -> Scene:
    """Back to four players. An empty slot gets ``empty``, and nothing scores it."""
    players = empty.players.expand(len(scene.ball), -1, -1).clone()
    static = empty.static.clone()
    players[:, list(who)] = scene.players
    static[list(who)] = scene.static
    return Scene(scene.ball, players, static)
