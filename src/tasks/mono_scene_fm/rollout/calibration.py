"""Does the network know how far its estimate is off?

The likelihood has a mean over all points, and the ball is one of a hundred of them. So its
log variance is looked at by itself here, beside that of the joints, for the place in the
image and for the depth. All errors are in the units of the likelihood, and those in the
image are the mean over its two axes.

    variance_ratio   the mean predicted variance over the mean squared error. 1 is right,
                     and less than 1 is too sure of itself
    scaled_error     the mean of the squared error over its own variance. 1 is right
    gain             how much better the likelihood is, in nats per axis, than with the one
                     best variance of every step. 0 is no knowledge of which points are off
    fifths           of the points by their predicted variance, from the surest on
    steps            the same for every step of the path alone
"""

from __future__ import annotations

from collections import defaultdict
from typing import NamedTuple

import torch
from torch import Tensor

from ..features.inputs import Row
from ..models.state import Scene
from ..selfcorrect.geometry import joints
from .objective import Scored
from .schedule import role
from .terms import View, placed, points_of
from .uncertainty import bounded

PARTS = dict(ball=slice(0, 1), joints=slice(1, None))
KINDS = "image", "depth"


class Errors(NamedTuple):
    """Of points that have a teacher."""

    square: Tensor  # N
    log_variance: Tensor  # N, within the limits
    step: Tensor  # N


def errors_of(view: View, x: Scored) -> dict[tuple[str, str], Errors]:
    """Of one prediction, by part and by kind. ``x`` has no gradient in what it has found."""
    cfg, found = view.cfg, view.clip.stats.decode(x.end)
    body = joints(view.fk, Scene(*(v[None] for v in found)))[0]
    place, valid = placed(view.clip, points_of(found, body), view.truth)
    units = place.new_tensor([cfg.nll_pixels, cfg.nll_pixels, cfg.nll_metres])
    square = ((place - view.truth.place) / units).square()
    square = torch.stack((square[..., :2].mean(-1), square[..., 2]), -1)
    logs = bounded(x.spread, cfg.log_variance)
    result = {}
    for part, which in PARTS.items():
        for i, kind in enumerate(KINDS):
            there = valid[:, which, i]
            own = square[:, which, i][there].float().cpu()
            said = logs[:, which, i][there].float().cpu()
            result[part, kind] = Errors(own, said, torch.full_like(own, x.step))
    return result


def likelihood(square: Tensor, log_variance: Tensor) -> Tensor:
    """Per axis and point, without the constants of the density."""
    return (square * torch.exp(-log_variance) + log_variance) / 2


def described(found: Errors, limits: tuple[float, float]) -> Row:
    square, logs, step = (x.double() for x in found)
    if not len(square):
        return dict(points=0)
    variance = logs.exp()
    best = torch.empty_like(square)
    for s in step.unique():
        here = step == s
        best[here] = square[here].mean().clamp_min(1e-12).log().clamp(*limits)
    own, constant = likelihood(square, logs).mean(), likelihood(square, best).mean()
    fifths = [
        dict(
            predicted=float(variance[part].mean().sqrt()),
            error=float(square[part].mean().sqrt()),
        )
        for part in logs.argsort().tensor_split(5)
        if len(part)
    ]
    return dict(
        points=len(square),
        error=float(square.mean().sqrt()),
        predicted=float(variance.mean().sqrt()),
        variance_ratio=float(variance.mean() / square.mean()),
        scaled_error=float((square / variance).mean()),
        nll=float(own),
        nll_of_one_variance_by_step=float(constant),
        gain=float(constant - own),
        fifths=fifths,
    )


def by_step(found: Errors, limits: tuple[float, float]) -> list[Row]:
    return [
        dict(step=int(s))
        | described(Errors(*(x[found.step == s] for x in found)), limits)
        for s in found.step.unique()
    ]


class Calibration:
    """Of many predictions, by what each has begun with, and of all together."""

    def __init__(self, limits: tuple[float, float]):
        self.limits = limits
        self.found: dict[tuple[str, str, str], list[Errors]] = defaultdict(list)

    def add(self, view: View, x: Scored) -> None:
        for (part, kind), errors in errors_of(view, x).items():
            for begun in ("all", role(x.draw, x.step)):
                self.found[part, kind, begun].append(errors)

    def report(self) -> list[Row]:
        rows = []
        for (part, kind, begun), every in self.found.items():
            found = Errors(*map(torch.cat, zip(*every, strict=True)))
            row: Row = dict(part=part, kind=kind, begun=begun)
            row |= described(found, self.limits)
            rows.append(row | dict(steps=by_step(found, self.limits)))
        return rows
