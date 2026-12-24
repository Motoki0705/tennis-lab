"""Weighted ground points and the residual left after courts explain them."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from src.synthetic_data_generation.alignment.court_search.hypotheses import (
    _CourtHypothesis,
)
from src.synthetic_data_generation.alignment.settings import CourtCandidateFitSettings
from src.synthetic_data_generation.alignment.whole_court import COURT_LINE_SEGMENTS


@dataclass(frozen=True, slots=True)
class _ResidualEvidenceContext:
    """Read-only residual points and their one reusable nearest-neighbour tree."""

    points: NDArray[np.float64]
    evidence_weights: NDArray[np.float64]
    nearest_tree: cKDTree


def _bounded_fit_evidence(
    fit_points_uv: NDArray[np.float64],
    *,
    evidence_weights: NDArray[np.float64],
    seed: int,
    settings: CourtCandidateFitSettings,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate and deterministically cap the shared fit-only sample."""
    points = np.asarray(fit_points_uv, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Measured fit line points must be a finite (N, 2) array.")
    weights = _positive_evidence_weights(
        evidence_weights,
        point_count=len(points),
        name="Measured fit evidence_weights",
    )
    if len(points) < 3:
        raise ValueError(
            "Measured fit line evidence is insufficient for court fitting."
        )
    if len(points) > settings.maximum_fit_points:
        rng = np.random.default_rng(seed)
        indices = np.sort(
            rng.choice(len(points), size=settings.maximum_fit_points, replace=False)
        )
        points = points[indices]
        weights = weights[indices]
    return points, weights


def _positive_evidence_weights(
    evidence_weights: NDArray[np.float64],
    *,
    point_count: int,
    name: str,
) -> NDArray[np.float64]:
    """Require one positive finite weight per evidence point and finite total mass."""
    weights = np.asarray(evidence_weights, dtype=np.float64)
    if (
        weights.shape != (point_count,)
        or not np.isfinite(weights).all()
        or np.any(weights <= 0.0)
        or not math.isfinite(float(np.sum(weights)))
    ):
        raise ValueError(f"{name} must contain one positive finite value per point.")
    return weights


def _proposal_explanation_for_hypotheses(
    hypotheses: Sequence[_CourtHypothesis],
    *,
    points: NDArray[np.float64],
    evidence_weights: NDArray[np.float64],
    settings: CourtCandidateFitSettings,
) -> tuple[
    tuple[float, ...],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Recompute weighted marginal explanations in the supplied search order."""
    original_evidence_sum = float(np.sum(evidence_weights))
    residual = np.asarray(points, dtype=np.float64)
    residual_weights = np.asarray(evidence_weights, dtype=np.float64)
    fractions: list[float] = []
    for hypothesis in hypotheses:
        residual_before = float(np.sum(residual_weights))
        residual, residual_weights = _suppress_assigned_evidence(
            residual,
            residual_weights,
            parameters=np.asarray(
                (
                    hypothesis.center_uv[0],
                    hypothesis.center_uv[1],
                    hypothesis.orientation_radians,
                    hypothesis.nht_scene_units_per_metre,
                ),
                dtype=np.float64,
            ),
            assignment_distance_metres=settings.evidence_assignment_distance_metres,
        )
        explained_fraction = (
            residual_before - float(np.sum(residual_weights))
        ) / original_evidence_sum
        if explained_fraction + 1.0e-12 < settings.minimum_explained_evidence_fraction:
            raise ValueError(
                "Refined inferred court no longer satisfies the weighted evidence "
                f"gate: {explained_fraction:.6f} < "
                f"{settings.minimum_explained_evidence_fraction:.6f}."
            )
        fractions.append(explained_fraction)
    return tuple(fractions), residual, residual_weights


def _prepare_residual_evidence(
    points: NDArray[np.float64],
    evidence_weights: NDArray[np.float64],
) -> _ResidualEvidenceContext:
    """Build one weight-aligned nearest-neighbour context per residual state."""
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError("Residual proposal evidence must be a finite (N, 2) array.")
    weights = _positive_evidence_weights(
        evidence_weights,
        point_count=len(values),
        name="Residual evidence_weights",
    )
    read_only = values.view()
    read_only.setflags(write=False)
    read_only_weights = weights.view()
    read_only_weights.setflags(write=False)
    return _ResidualEvidenceContext(
        points=read_only,
        evidence_weights=read_only_weights,
        nearest_tree=cKDTree(read_only),
    )


def _unassigned_point_mask(
    points: NDArray[np.float64],
    *,
    parameters: NDArray[np.float64],
    assignment_distance_metres: float,
) -> NDArray[np.bool_]:
    """Return points outside the exact regulation-segment assignment corridor."""
    values = np.asarray(parameters, dtype=np.float64)
    center = values[:2]
    orientation = float(values[2])
    scale = float(values[3])
    cosine = math.cos(orientation)
    sine = math.sin(orientation)
    rotation = np.asarray(((cosine, -sine), (sine, cosine)), dtype=np.float64)
    points_court = (np.asarray(points, dtype=np.float64) - center) @ rotation / scale
    minimum_distances: NDArray[np.float64] = np.full(
        len(points_court), np.inf, dtype=np.float64
    )
    for segment in COURT_LINE_SEGMENTS:
        start = np.asarray(segment.start, dtype=np.float64)
        end = np.asarray(segment.end, dtype=np.float64)
        direction = end - start
        fraction = np.clip(
            ((points_court - start) @ direction) / float(direction @ direction),
            0.0,
            1.0,
        )
        closest = start + fraction[:, None] * direction
        distances = np.linalg.norm(points_court - closest, axis=1)
        minimum_distances = np.minimum(minimum_distances, distances)
    return np.asarray(
        minimum_distances > assignment_distance_metres,
        dtype=np.bool_,
    )


def _suppress_assigned_points(
    points: NDArray[np.float64],
    *,
    parameters: NDArray[np.float64],
    assignment_distance_metres: float,
) -> NDArray[np.float64]:
    """Suppress point evidence assigned to one regulation court."""
    keep = _unassigned_point_mask(
        points,
        parameters=parameters,
        assignment_distance_metres=assignment_distance_metres,
    )
    return np.asarray(points[keep], dtype=np.float64)


def _suppress_assigned_evidence(
    points: NDArray[np.float64],
    evidence_weights: NDArray[np.float64],
    *,
    parameters: NDArray[np.float64],
    assignment_distance_metres: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Suppress aligned point/weight evidence without losing correspondence."""
    weights = np.asarray(evidence_weights, dtype=np.float64)
    if weights.shape != (len(points),):
        raise ValueError("Evidence weights must align one-to-one with points.")
    keep = _unassigned_point_mask(
        points,
        parameters=parameters,
        assignment_distance_metres=assignment_distance_metres,
    )
    return (
        np.asarray(points[keep], dtype=np.float64),
        np.asarray(weights[keep], dtype=np.float64),
    )
