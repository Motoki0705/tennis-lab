"""Where the heads look: Partial 2D RoPE of the attentions to the grids of the video.

Each of the first half of the heads is bound to one point of the last estimate, the ball
itself or a joint of the player. Half of the channels of such a head turn with the place of
that point in the image, and with the place of the patch. Of a query at p and a patch at a,

    score = (q_turn R(a - p) k_turn + q_pass k_pass) / sqrt(D)

The other heads, and the values of all of them, do not turn.

A point without a valid projection turns nothing: its own query and head see the keys as
they were. So a bound head holds both, the turned channels of a key beside all channels of
it, and a query has zeros where it does not look:

    key      R(a) k_turn   k_turn   k_pass
    query    R(p) q_turn   0        q_pass       with a valid point
             0             q_turn   q_pass       without one

Every query goes this one way, whatever the others beside it have.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F

from src.utils.schema.player import SMPLH_JOINT_IDX

from ..generate_dataset.inputs import IMAGE_SIZE
from ..models.transformer import rotate
from ..selfcorrect.network import Attention, rms_norm, to_grids

# Of the first six heads, for a player. Left and right are those of the player. All six
# look at the one point of the ball.
JOINTS_OF_HEADS = tuple(
    SMPLH_JOINT_IDX[name]
    for name in (
        "pelvis",
        "head",
        "left_wrist",
        "right_wrist",
        "left_ankle",
        "right_ankle",
    )
)
BOUND = len(JOINTS_OF_HEADS)


def frequencies(count: int, periods: tuple[float, float]) -> Tensor:
    """Radians per patch, the same for x and y. The periods are patches, from the first
    to the last one in equal ratios."""
    shortest, longest = periods
    steps = torch.linspace(0, 1, count, dtype=torch.float64)
    found: Tensor = 2 * math.pi / (shortest * (longest / shortest) ** steps)
    return found.float()


def in_patches(uv: Tensor, grid: tuple[int, int]) -> Tensor:
    """Pixels to patches, x and y. The image begins at pixel -0.5 and at patch 0."""
    size = [n / cells for n, cells in zip(IMAGE_SIZE, reversed(grid), strict=True)]
    return (uv + 0.5) / uv.new_tensor(size)


def centres(grid: tuple[int, int]) -> Tensor:
    """[cells,2]: x and y of every patch, row by row."""
    rows, columns = grid
    y, x = torch.meshgrid(torch.arange(rows), torch.arange(columns), indexing="ij")
    return torch.stack((x, y), -1).flatten(0, 1) + 0.5


def phase(place: Tensor, omega: Tensor) -> Tensor:
    """[...,2] to [...,2n]: by frequency, and for each one x and then y."""
    found: Tensor = (place[..., None, :] * omega[:, None]).flatten(-2)
    return found


class Look(NamedTuple):
    """Where the bound heads of the queries of N scenes look, by grid of two frames."""

    phase: Tensor  # G,H,N,2O,pairs
    valid: Tensor  # G,H,N,2O,1

    @classmethod
    def at(cls, place: Tensor, valid: Tensor, omega: Tensor) -> Look:
        """``place`` [N,F,O,H,2] in patches, and ``valid`` [N,F,O,H]."""
        heads = place.shape[3]

        def by_head(x: Tensor) -> Tensor:
            return to_grids(x.flatten(3)).unflatten(-1, (heads, -1)).movedim(-2, 1)

        return cls(by_head(phase(place, omega)), by_head(valid[..., None]))

    def all(self) -> Look:
        """As one row of queries, those of all scenes."""
        return Look(*(x.flatten(2, 3) for x in self))

    def of(self, scene: int) -> Look:
        return Look(*(x[:, :, scene] for x in self))


class Keys(NamedTuple):
    """Of a grid. Whoever keeps them for several steps keeps them for any place."""

    bound: Tensor  # G,H,cells,3D/2: turned, and as they were
    free: Tensor  # G,H,cells,D
    value: Tensor  # G,2H,cells,D


class GridAttention(Attention):
    """With the weights of any other attention, and no more."""

    def __init__(self, width: int, heads: int, context: int):
        super().__init__(width, heads, context)
        self.turning = width // heads // 2

    def keys(self, context: Tensor, patches: Tensor) -> Keys:
        """``patches`` [cells,pairs] are the phases of the centres."""
        key = self.split(self.key(context))
        # Normalized apart, so that the graph does not keep the bound ones twice.
        bound, free = rms_norm(key[:, :BOUND]), rms_norm(key[:, BOUND:])
        turned = rotate(bound[..., : self.turning], patches)
        return Keys(
            torch.cat((turned, bound), -1), free, self.split(self.value(context))
        )

    def look(self, x: Tensor, seen: Keys, at: Look) -> Tensor:
        """[G,Q,D] of the queries ``x``. ``at`` has one place for each of them."""
        q = rms_norm(self.split(self.query(x)))
        q = q * self.gain.to(q.dtype)
        bound, free = q[:, :BOUND], q[:, BOUND:]
        turn, rest = bound.split((self.turning, q.shape[-1] - self.turning), -1)
        wide = torch.cat(
            (
                torch.where(at.valid, rotate(turn, at.phase), 0.0),
                torch.where(at.valid, 0.0, turn),
                rest,
            ),
            -1,
        )
        values = seen.value[:, :BOUND], seen.value[:, BOUND:]
        found = (
            F.scaled_dot_product_attention(
                wide, seen.bound, values[0], scale=1 / math.sqrt(q.shape[-1])
            ),
            F.scaled_dot_product_attention(free, seen.free, values[1]),
        )
        result: Tensor = self.out(torch.cat(found, 1).transpose(1, 2).flatten(-2))
        return result
