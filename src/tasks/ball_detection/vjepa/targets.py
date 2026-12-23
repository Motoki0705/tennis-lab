"""Heatmap teachers of one view, paired like its features."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from src.tasks.ball_detection.evaluation.top_point.cases import Case
from src.tasks.ball_detection.vjepa.grid import (
    Size,
    inside_image,
    source_to_uv,
    to_pairs,
)


@dataclass(frozen=True)
class PairTargets:
    """``valid`` marks observed points inside the image and nothing else.

    Every other frame is unknown, not a frame without a ball, so it must stay
    out of the objective: both of its masks are this ``valid``.
    """

    uv: Tensor  # float32 [T, 2, 2]; NaN where not valid
    valid: Tensor  # bool [T, 2]
    observed: int
    outside_image: int

    @property
    def usable(self) -> NDArray[np.int64]:
        """Time steps with at least one teacher."""
        steps: NDArray[np.int64] = np.flatnonzero(self.valid.any(dim=1).numpy())
        return steps


def pair_targets(case: Case, heatmap: Size) -> PairTargets:
    if case.xy.shape != (len(case.frame), 2):
        raise ValueError(f"{case.key}: one point per 30 Hz frame is required")
    observed = case.observed
    inside = inside_image(case.xy)
    uv = np.where(inside[:, None], source_to_uv(case.xy, heatmap), np.nan)
    return PairTargets(
        torch.from_numpy(to_pairs(uv, np.nan)).float(),
        torch.from_numpy(to_pairs(inside, False)),
        int(observed.sum()),
        int((observed & ~inside).sum()),
    )


def summary(targets: Sequence[PairTargets]) -> dict[str, int]:
    return dict(
        views=len(targets),
        pairs=sum(len(t.valid) for t in targets),
        usable_pairs=sum(len(t.usable) for t in targets),
        observed_points=sum(t.observed for t in targets),
        points_outside_image=sum(t.outside_image for t in targets),
        teacher_points=sum(int(t.valid.sum()) for t in targets),
    )
