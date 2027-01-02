"""How sure the network is of its estimate: a Gaussian around every projected point.

A point has one log variance for both axes of the image and one for its depth along the
axis of the camera. Both are of errors in units: ``pixels`` and ``metres`` are the lengths
that count as 1. The constants of the density are left out, so the loss may be negative.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

from ..selfcorrect.physics import mean


class Counts(NamedTuple):
    """Points behind each mean. The mean of none is 0, which these tell from no error."""

    image: Tensor
    depth: Tensor


class Nll(NamedTuple):
    image: Tensor  # mean over the points with a valid projection
    depth: Tensor  # mean over the points with a valid depth
    counts: Counts

    @property
    def total(self) -> Tensor:
        return self.image + self.depth


def bounded(raw: Tensor, limits: tuple[float, float]) -> Tensor:
    """The log variance within ``limits``, from any number ``a`` of the network.

        s = low + (high - low) sigmoid(a)

    With limits of +-log(64) that is log(64) (2 sigmoid(a) - 1) of #5081: 0 gives the
    variance 1, and none is below 1/64 or above 64. Errors are not cut off. ``nll`` applies
    this. What else reads the log variance has to apply it as well, with the same limits.
    """
    low, high = limits
    if not low < high:
        raise ValueError(f"Expected two limits in order, got {limits}")
    return low + (high - low) * torch.sigmoid(raw.float())


def nll(
    predicted: Tensor,
    teacher: Tensor,
    log_var: Tensor,
    valid: Tensor,
    *,
    pixels: float,
    metres: float,
    limits: tuple[float, float],
) -> Nll:
    """Of the points of one prediction, whatever its leading dimensions are.

    ``predicted`` and ``teacher`` [...,3] are u and v in pixels and the depth in metres.
    ``log_var`` [...,2] is what the network says, before ``bounded``. ``valid`` [...,2] is
    boolean, for the projection and for the depth: one of them may be valid alone. What is
    not valid may hold any number, and gets no gradient.

    The gradient goes into the estimate and into the log variance alike.
    """
    points = predicted.shape
    if (
        points[-1:] != (3,)
        or teacher.shape != points
        or log_var.shape != (*points[:-1], 2)
        or valid.shape != log_var.shape
        or valid.dtype != torch.bool
    ):
        raise ValueError(
            "Expected points [...,3] twice, log variances [...,2] and booleans [...,2], "
            f"got {[tuple(x.shape) for x in (predicted, teacher, log_var, valid)]} "
            f"and {valid.dtype}"
        )
    if not (pixels > 0 and metres > 0):
        raise ValueError(f"Expected units above 0, got {pixels} px and {metres} m")
    on_image, in_depth = valid.unbind(-1)
    used = valid[..., [0, 0, 1]]
    # Masked before the difference, so that no infinity and no NaN reaches a gradient.
    p, q = (torch.where(used, x.float(), 0.0) for x in (predicted, teacher))
    error = (p - q) / p.new_tensor([pixels, pixels, metres])
    s = bounded(torch.where(valid, log_var.float(), 0.0), limits)
    square = error.square()
    image = (torch.exp(-s[..., 0]) * square[..., :2].sum(-1) + 2 * s[..., 0]) / 2
    depth = (torch.exp(-s[..., 1]) * square[..., 2] + s[..., 1]) / 2
    return Nll(
        mean(image, on_image.float()),
        mean(depth, in_depth.float()),
        Counts(on_image.sum(), in_depth.sum()),
    )
