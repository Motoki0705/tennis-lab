"""How the drawing shows predicted contacts: marks around the ball, and who hits it.

Every kind of contact has its own pixels around the ball, outside of its ring, so three
at once never cover each other. The more probable a contact, the less is left of the video
below its mark. A line goes around the body of a player who may be hitting.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeAlias

import torch
from torch import Tensor
from torch.nn import functional as F

Colour: TypeAlias = tuple[int, int, int]


@dataclass(frozen=True)
class Look:
    """All that is a matter of taste. Lengths are pixels of the image of 768 x 448."""

    shape: str  # of the marks: a name of ``SHAPES``
    reach: tuple[float, float]  # the marks lie between these distances from the ball
    colours: tuple[Colour, Colour, Colour]  # shot, bounce, net
    opacity: int  # percent of that colour for a contact that is certain
    outline: str  # "outside" the body of the hitter, or "inside" along its edge
    outline_width: int
    outline_colour: Colour | None  # None: that of the player
    outline_opacity: int  # percent, for a player who certainly hits the ball


# Not decided yet: the samples of ``samples.py`` are there to choose by eye. No colour is
# that of a player or of the ring of the ball. The line has the colour of the shot.
LOOK = Look(
    shape="sides",
    reach=(11.0, 24.0),
    colours=((255, 255, 255), (0, 255, 255), (255, 128, 0)),
    opacity=80,
    outline="outside",
    outline_width=2,
    outline_colour=(255, 255, 255),
    outline_opacity=80,
)


@dataclass(frozen=True)
class Marks:
    """What one prediction says about the contacts of its own scene, as probabilities.

    Made with ``of`` from the scores of the network. There is no place for a teacher.
    """

    event: Tensor  # T,3: shot, bounce, net
    hitter: Tensor  # T,P: of a shot, times that of this player. P as in ``DrawnScene``

    @classmethod
    def of(cls, logits: Tensor, hitter: Tensor) -> Marks:
        """From [T,3] logits, and [T,P] scores of the players on the court."""
        event = logits.detach().float().sigmoid()
        share = hitter.detach().float().softmax(-1)
        return cls(event, event[:, :1] * share)

    def check(self, ball: Tensor, players: int) -> None:
        t = len(ball)
        shapes = tuple(self.event.shape), tuple(self.hitter.shape)
        if shapes != ((t, 3), (t, players)):
            raise ValueError(
                f"Expected marks [{t},3] and [{t},{players}], got {shapes}"
            )
        if self.event.device != ball.device or self.hitter.device != ball.device:
            raise ValueError("Expected marks beside the scene")
        good = [((x >= 0) & (x <= 1)).all() for x in (self.event, self.hitter)]
        # Shares of one shot. Without its probability they would be too many.
        good.append((self.hitter.sum(-1) <= self.event[:, 0] + 1e-3).all())
        if not torch.stack(good).all():
            raise ValueError(
                "Expected probabilities, and hitters that share that of the shot"
            )

    def part(self, start: int, end: int) -> Marks:
        return Marks(self.event[start:end], self.hitter[start:end])


def sides(x: Tensor, y: Tensor, reach: tuple[float, float]) -> Tensor:
    """Arcs: the shot above the ball, the bounce below it, the net on both sides."""
    ring = between(x, y, *reach)
    up_down, left_right = y.abs() - x.abs() >= 2, x.abs() - y.abs() >= 2
    return chosen(ring & up_down & (y < 0), ring & up_down & (y > 0), ring & left_right)


def rings(x: Tensor, y: Tensor, reach: tuple[float, float]) -> Tensor:
    """Rings around each other: the shot, the bounce, and the net outermost."""
    step = (reach[1] - reach[0]) / 3
    return chosen(
        *(
            between(x, y, reach[0] + i * step, reach[0] + (i + 1) * step - 1)
            for i in range(3)
        )
    )


def signs(x: Tensor, y: Tensor, reach: tuple[float, float]) -> Tensor:
    """A cross for the shot, a triangle on the ground for the bounce, two posts."""
    inner, outer = reach
    wide, high = x.abs(), y.abs()
    return chosen(
        between(x, y, *reach) & ((wide - high).abs() <= 4),
        (y >= inner) & (y <= outer) & (wide <= 0.55 * y),
        (wide >= inner + 2) & (wide <= outer - 3) & (high <= 8),
    )


SHAPES: dict[str, Callable[[Tensor, Tensor, tuple[float, float]], Tensor]] = dict(
    sides=sides, rings=rings, signs=signs
)


def between(x: Tensor, y: Tensor, inner: float, outer: float) -> Tensor:
    square = x.square() + y.square()
    return (square >= inner**2) & (square <= outer**2)


def chosen(*kinds: Tensor) -> Tensor:
    """0 where there is no mark, else 1 + its kind."""
    result = torch.zeros_like(kinds[0], dtype=torch.long)
    for i, on in enumerate(kinds):
        result = torch.where(on, i + 1, result)
    return result


def percent(probability: Tensor, most: int) -> Tensor:
    """Whole percents, which never fall where the probability rises."""
    return (probability.float() * most + 0.5).floor().int()


def blend(frames: Tensor, colours: Tensor, share: Tensor) -> Tensor:
    """``share`` [T,H,W] percent of the colours [T,H,W,3], in whole numbers.

    Of 0 percent nothing changes, whatever the colour is.
    """
    part = share[..., None]
    mixed = frames.int() * (100 - part) + colours.int() * part + 50
    return mixed.div(100, rounding_mode="floor").to(torch.uint8)


def table(colours: Sequence[Colour], like: Tensor) -> Tensor:
    """Row 0 is for pixels without a colour."""
    return torch.tensor(((0, 0, 0), *colours), dtype=torch.uint8, device=like.device)


def draw_contacts(
    frames: Tensor, x: Tensor, y: Tensor, front: Tensor, event: Tensor, look: Look
) -> Tensor:
    """``x`` and ``y`` [T,H,W] are the way from the ball, ``front`` [T] if it is seen."""
    kind = SHAPES[look.shape](x, y, look.reach)
    strength = F.pad(percent(event, look.opacity), (1, 0)) * front[:, None]
    share = strength.gather(1, kind.flatten(1)).view_as(kind)
    return blend(frames, table(look.colours, frames)[kind], share)


def draw_hitter(
    frames: Tensor,
    owner: Tensor,
    depth: Tensor,
    hitter: Tensor,
    free: Tensor,
    colours: Sequence[Colour],
    look: Look,
) -> Tensor:
    """A line along the visible edge of every body, against all that is behind it.

    ``owner`` [T,H,W] is who is seen at a pixel: 0 for nobody, else 1 + the index of the
    player. ``depth`` [T,P] tells who stands before whom, and so on whose side the edge
    between two bodies is. There is no line where somebody nearer covers the edge, and none
    along that nearer body. ``free`` [T,H,W] are the pixels that may change.
    """
    if look.outline not in ("outside", "inside"):
        raise ValueError(f"Unknown side of an outline: {look.outline}")
    behind = F.pad(depth, (1, 0), value=torch.inf)
    seen = behind.gather(1, owner.flatten(1).long()).view_as(owner)
    strength = percent(hitter, look.outline_opacity)
    share = torch.zeros_like(owner, dtype=torch.int32)
    who = torch.zeros_like(owner, dtype=torch.long)
    for i in range(hitter.shape[1]):
        own, beyond = owner == i + 1, seen > depth[:, i, None, None]
        if look.outline == "outside":
            line = beyond & close(own, look.outline_width)
        else:
            line = own & close(beyond, look.outline_width)
        new = (line & free) * strength[:, i, None, None]
        # Two lines may share a pixel between the bodies. The more probable one is seen.
        who, share = torch.where(new > share, i + 1, who), torch.maximum(new, share)
    if look.outline_colour is not None:
        colours = (look.outline_colour,) * len(colours)
    return blend(frames, table(colours, frames)[who], share)


def close(on: Tensor, width: int) -> Tensor:
    """Pixels with one of ``on`` at most ``width`` rows and columns away. Nothing is known
    beyond the image, so it has no edge along its border."""
    near = F.max_pool2d(on.float()[:, None], 2 * width + 1, stride=1, padding=width)
    return near[:, 0] > 0
