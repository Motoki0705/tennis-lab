"""Attribute missing 2D ball observations to their first failed acceptance stage."""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray


class AcceptanceStage(IntEnum):
    NONE = 0
    TOP_SCORE = 1
    SCORE_THRESHOLD = 2
    LINEAR_GATE = 3
    CONSENSUS = 4
    LOESS = 5


@dataclass(frozen=True, slots=True)
class AcceptanceLosses:
    view_stage: NDArray[np.uint8]  # (V,T), first lost near candidate in each view
    pair_stage: NDArray[np.uint8]  # (T,), first stage leaving fewer than two near views
    accepted: NDArray[np.bool_]  # (V,T), candidate meets the full acceptance chain


def first_acceptance_losses(
    candidate_near: NDArray[np.bool_],
    *,
    top_score: NDArray[np.bool_],
    score_threshold: NDArray[np.bool_],
    linear_gate: NDArray[np.bool_],
    consensus: NDArray[np.bool_],
    loess: NDArray[np.bool_],
) -> AcceptanceLosses:
    """Count a view only once, and a frame only when it started with two near views."""
    stages = (
        (AcceptanceStage.TOP_SCORE, top_score),
        (AcceptanceStage.SCORE_THRESHOLD, score_threshold),
        (AcceptanceStage.LINEAR_GATE, linear_gate),
        (AcceptanceStage.CONSENSUS, consensus),
        (AcceptanceStage.LOESS, loess),
    )
    shape = candidate_near.shape
    if (
        candidate_near.ndim != 2
        or shape[0] < 2
        or candidate_near.dtype != bool
        or any(mask.shape != shape or mask.dtype != bool for _, mask in stages)
    ):
        raise ValueError(
            "Acceptance requires boolean masks on the same view and frame axes"
        )

    surviving = candidate_near.copy()
    has_pair = surviving.sum(axis=0) >= 2
    view_stage = np.zeros(shape, np.uint8)
    pair_stage = np.zeros(shape[1], np.uint8)
    for stage, passed in stages:
        view_stage[surviving & ~passed] = stage
        surviving &= passed
        next_pair = surviving.sum(axis=0) >= 2
        pair_stage[has_pair & ~next_pair] = stage
        has_pair = next_pair
    return AcceptanceLosses(view_stage, pair_stage, surviving)
