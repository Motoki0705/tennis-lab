"""What a step reads of the estimate before it: its points in the image, as they are.

Beside the seven numbers of E035, without their coarse positions, every point has the two
log variances that the network gave it. The same points tell its heads where to look.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor

from ..selfcorrect.geometry import Camera, Points, project, told
from ..selfcorrect.network import JOINTS
from ..selfcorrect.network import VALUES as WITHOUT_SPREAD
from .rope import BOUND, JOINTS_OF_HEADS

VALUES = WITHOUT_SPREAD + 2  # of a point


class History(NamedTuple):
    """For some scenes of a batch, without a gradient. The others read none."""

    rows: tuple[int, ...]  # which scenes
    values: Tensor  # M,F,J,9 in their order
    points: Points  # M,F,J


def values(now: Points, start: Points, spread: Tensor) -> Tensor:
    """[N,F,J,9]: position 2, depth, displacement from ``start`` 2, whether either of them
    is valid, and ``spread``, the log variances in the image and of the depth.

    All but the two marks are zero where the point is not valid.
    """
    there = now.valid[..., None]
    return torch.cat((told(now, start, now.uv), torch.where(there, spread, 0.0)), -1)


def history(rows: Sequence[int], now: Points, start: Points, spread: Tensor) -> History:
    return History(tuple(rows), values(now, start, spread), now)


def of_heads(points: Points) -> tuple[Tensor, Tensor]:
    """Pixels [N,F,1+P,H,2] and whether they are valid, for the heads that are bound."""
    players = (points.valid.shape[2] - 1) // JOINTS
    joints = torch.tensor(JOINTS_OF_HEADS)
    index = torch.stack(
        [torch.zeros(BOUND, dtype=torch.long)]
        + [1 + JOINTS * p + joints for p in range(players)]
    ).to(points.valid.device)
    return points.uv[:, :, index], points.valid[:, :, index]


def on_image(camera: Camera, xyz: Tensor) -> tuple[Tensor, Tensor]:
    """[...,3] of u, v and the depth, with a gradient, and whether u and v are valid. The
    depth always is, also of a point behind the camera."""
    uv, _, valid = project(camera, xyz)
    depth = xyz @ camera.R[2] + camera.t[2]
    return torch.cat((uv, depth[..., None]), -1), valid
