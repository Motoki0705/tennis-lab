"""Euler steps that see their last estimate again, as the rollouts of the training do.

    x_hat  = x + (1 - s) v     the end of the path as step t sees it, t = 1 ... K
    x_next = x + v / K         with s = (t - 1) / K

Step t + 1 reads the points of x_hat with their log variances, and its drawing if step t
was one to draw. A drawing begins with the original frames, shows what the same step says
about the contacts, and is read once. Nothing is smoothed.

The points also have the way that they have moved, from an estimate before. Which one is a
rule of the sampler, see ``Displacements``. All that two generations of a clip differ in,
beside their noise, is what each of their steps reads: a ``Read``. Two of them that have
read the same until a step are the same until there, see ``conditions.tree``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal, NamedTuple, TypeAlias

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

# Where the displacements that step t + 1 reads begin. Step t is a start if it is drawn, or
# if a generation without drawings has to read the same displacements as one with them.
#   step-before   at the estimate of step t, and so they are 0, if it is a start or the
#                 first step. Else at that of step t - 1. The training has these two alone
#   last-start    at the last start until step t. Before the first one they are not valid
Displacements: TypeAlias = Literal["step-before", "last-start"]


class Read(NamedTuple):
    """What a step reads, beside the points of the estimate of the step before it."""

    redrawn: bool  # also as a drawing
    since: int  # the step where the displacements begin, or 0: they are not valid


Reads: TypeAlias = tuple[Read, ...]  # of the steps 2 ... K


def reads_of(
    steps: int, *, drawing: Sequence[int], starts: Sequence[int], rule: Displacements
) -> Reads:
    """``drawing`` are the steps whose estimate is drawn, any but the last one. They are
    starts, and so are the other ``starts``."""
    if any(not 1 <= t < steps for t in (*drawing, *starts)):
        raise ValueError("Only steps before the last one can be drawn")
    begin = {*drawing, *starts}

    def since(t: int) -> int:
        if rule == "last-start":
            return max((x for x in begin if x <= t), default=0)
        return t if t in begin or t == 1 else t - 1

    return tuple(Read(t in drawing, since(t)) for t in range(1, steps))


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
    read: Read | None  # nothing in the first step


class Sample(NamedTuple):
    scene: Scene  # in metres, after the last step
    steps: list[Step]
    calls: dict[str, int]


class Place(NamedTuple):
    """Between two steps, on the device of the network."""

    state: Scene
    points: tuple[Points, ...]  # of the estimates of all steps so far
    ends: Ends | None  # what the last one has seen, and its scores of the feet
    feet: Tensor | None

    @property
    def last(self) -> Ends:
        if self.ends is None:
            raise ValueError("No step has been made yet")
        return self.ends


class Steps:
    """Of one clip. A ``Place`` stays as it is, so several steps may go on from it."""

    def __init__(
        self,
        network: SceneNetwork,
        fk: LimbFK,
        clip: Clip,
        frames: int,
        redraw: Redraw | None = None,
        film: Callable[[], Tensor] | None = None,
    ):
        """``film`` gives the original frames, and is asked only if something is drawn."""
        self.network, self.clip, self.frames = network, clip, frames
        self.fk, self.redraw, self.film = fk, redraw, film
        self.pictures: Tensor | None = None
        with torch.no_grad():
            self.passes = Passes(network, fk, clip)

    def begin(self, seed: int) -> Place:
        rng = torch.Generator(device=self.clip.features.device).manual_seed(seed)
        players = self.clip.stats.mean.players.shape[0]
        return Place(noise(1, self.frames, players, rng), (), None, None)

    def drawing(self, place: Place) -> Tensor:
        """The features of the last estimate, drawn into the video."""
        if self.redraw is None or self.film is None:
            raise ValueError("Drawing needs a renderer and the frames")
        if self.pictures is None:
            self.pictures = self.film()
        self.passes.calls["drawings"] += 1
        found: Tensor = place.last.drawn(0, self.redraw, self.clip, self.pictures)
        return found

    def take(self, place: Place, read: Read | None, picture: Tensor | None) -> Place:
        """``picture`` is what ``drawing`` has given, if ``read`` asks for it."""
        t, steps = len(place.points) + 1, self.network.cfg.steps
        if t > steps or (read is None) != (t == 1):
            raise ValueError(f"Step {t} of {steps} cannot read {read}")
        if (picture is not None) != (read is not None and read.redrawn):
            raise ValueError("A drawing that is not read, or none to read")
        seen = None
        if read is not None:
            now, spread = place.last.points, place.last.spread
            since = place.points[read.since - 1] if read.since else nowhere(now)
            seen = history([0], now, since, spread)
        pictures = {} if picture is None else {0: picture}
        with torch.no_grad():
            prediction, clean = self.passes(place.state, [t], seen, pictures)
            ends = self.passes.ends(prediction, clean)
            state = each(lambda x, v: x + v / steps, place.state, prediction.velocity)
        return Place(state, (*place.points, ends.points), ends, prediction.feet[0])

    def told(self, place: Place, read: Read | None) -> Step:
        """Of the step that has led to this place."""
        ends, feet = place.last, place.feet
        assert feet is not None
        estimate = Scene(*(x[0] for x in ends.metres))
        body = joints(self.fk, ends.metres)[0]
        where, projected = on_image(self.clip.camera, points_of(estimate, body))
        return Step(
            len(place.points),
            Scene(*(x.cpu() for x in estimate)),
            where.cpu(),
            projected.cpu(),
            ends.spread[0].cpu(),
            Events(*(x[0].cpu() for x in ends.events)),
            feet.cpu(),
            read,
        )

    def scene(self, place: Place) -> Scene:
        """The state itself in metres, which is the last estimate after the last step."""
        found = Scene(*(x[0].cpu() for x in self.clip.stats.decode(place.state)))
        if not all(x.isfinite().all() for x in found):
            raise FloatingPointError("Non-finite generated state")
        return found


def sample(
    network: SceneNetwork,
    fk: LimbFK,
    clip: Clip,
    frames: int,
    seed: int,
    *,
    drawing: Sequence[int],
    starts: Sequence[int],
    rule: Displacements,
    redraw: Redraw | None = None,
    film: Callable[[], Tensor] | None = None,
) -> Sample:
    """One generation, see ``reads_of``."""
    reads = reads_of(network.cfg.steps, drawing=drawing, starts=starts, rule=rule)
    if drawing and (redraw is None or film is None):
        raise ValueError("Drawing needs a renderer and the frames")
    steps = Steps(network, fk, clip, frames, redraw, film)
    place, found = steps.begin(seed), []
    for read in (None, *reads):
        picture = steps.drawing(place) if read is not None and read.redrawn else None
        place = steps.take(place, read, picture)
        found.append(steps.told(place, read))
    return Sample(steps.scene(place), found, dict(steps.passes.calls))
