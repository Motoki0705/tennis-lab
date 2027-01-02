"""Euler steps that see their last estimate again, as the rollouts of the training do.

    x_hat  = x + (1 - s) v     the end of the path as step t sees it, t = 1 ... K
    x_next = x + v / K         with s = (t - 1) / K

Step t + 1 reads the points of x_hat with their log variances, and its drawing if step t
was one to draw. A drawing begins with the original frames, shows what the same step says
about the contacts, and is read once. Nothing is smoothed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

import torch
from torch import Tensor

from ..models.feedback import LimbFK
from ..models.state import Scene
from ..selfcorrect.geometry import Points, joints, nowhere
from ..selfcorrect.network import Events
from ..selfcorrect.objective import Clip, each, noise
from .geometry import history, on_image
from .network import SceneNetwork
from .objective import Ends, Passes, Redraw
from .terms import points_of


class Step(NamedTuple):
    """What a step has read and said. All tensors are on the CPU, without a batch."""

    number: int
    estimate: Scene  # x_hat in metres
    # Of the ball and then the joints of every player, as the likelihood has them: F,J,3
    # with u, v and the depth, whether u and v are valid, and F,J,2 how sure the step is of
    # its place in the image and of the depth, in the units of the settings.
    place: Tensor
    projected: Tensor
    log_variance: Tensor
    events: Events
    feet: Tensor  # F,P,2,3: scores, see ``Prediction``
    read: bool  # the step before it
    redrawn: bool  # also as a drawing
    draws: bool  # the next step gets one


class Sample(NamedTuple):
    scene: Scene  # in metres, after the last step
    steps: list[Step]
    calls: dict[str, int]


def sample(
    network: SceneNetwork,
    fk: LimbFK,
    clip: Clip,
    frames: int,
    seed: int,
    *,
    drawing: Sequence[int],
    starts: Sequence[int],
    redraw: Redraw | None = None,
    film: Callable[[], Tensor] | None = None,
) -> Sample:
    """``drawing`` are the steps whose estimate is drawn, any but the last one. The
    displacements start there, and also at ``starts``, where nothing is drawn.

    ``film`` gives the original frames, and is asked only if something is drawn.
    """
    cfg = network.cfg
    if any(not 1 <= t < cfg.steps for t in (*drawing, *starts)):
        raise ValueError("Only steps before the last one can be drawn")
    if drawing and (redraw is None or film is None):
        raise ValueError("Drawing needs a renderer and the frames")
    device = clip.features.device
    rng = torch.Generator(device=device).manual_seed(seed)
    found: list[Step] = []
    with torch.no_grad():
        state = noise(1, frames, clip.stats.mean.players.shape[0], rng)
        passes = Passes(network, fk, clip)
        pictures = film() if drawing and film is not None else None
        before: Ends | None = None
        start: Points | None = None  # of the displacements
        picture: dict[int, Tensor] = {}
        for t in range(1, cfg.steps + 1):
            read = None
            if before is not None:
                since = nowhere(before.points) if start is None else start
                read = history([0], before.points, since, before.spread)
            prediction, clean = passes(state, [t], read, picture)
            ends = passes.ends(prediction, clean)
            estimate = Scene(*(x[0] for x in ends.metres))
            body = joints(fk, ends.metres)[0]
            place, projected = on_image(clip.camera, points_of(estimate, body))
            found.append(
                Step(
                    t,
                    Scene(*(x.cpu() for x in estimate)),
                    place.cpu(),
                    projected.cpu(),
                    ends.spread[0].cpu(),
                    Events(*(x[0].cpu() for x in ends.events)),
                    prediction.feet[0].cpu(),
                    read=before is not None,
                    redrawn=bool(picture),
                    draws=t in drawing,
                )
            )
            picture = {}
            if t in drawing and redraw is not None:
                picture = {0: ends.drawn(0, redraw, clip, pictures)}
                passes.calls["drawings"] += 1
            if t in drawing or t in starts:
                start = ends.points
            before = ends
            state = each(lambda x, v: x + v / cfg.steps, state, prediction.velocity)
        end = clip.stats.decode(state)
    scene = Scene(*(x[0].cpu() for x in end))
    if not all(x.isfinite().all() for x in scene):
        raise FloatingPointError("Non-finite generated state")
    return Sample(scene, found, dict(passes.calls))
