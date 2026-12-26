"""Optimize one court pose against weighted residual evidence."""

from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import differential_evolution
from scipy.spatial import cKDTree

from src.synthetic_data_generation.alignment.court_search.hypotheses import (
    _CourtHypothesis,
)
from src.synthetic_data_generation.alignment.court_search.residual_evidence import (
    _positive_evidence_weights,
    _ResidualEvidenceContext,
)
from src.synthetic_data_generation.alignment.court_search.search_space import (
    _CenterTile,
)
from src.synthetic_data_generation.alignment.court_search.topology import (
    _native_parameters_topology_compatible,
)
from src.synthetic_data_generation.alignment.settings import CourtCandidateFitSettings
from src.synthetic_data_generation.alignment.whole_court import transform_template_2d

_MAXIMUM_TILE_OPTIMIZER_WORKERS = 8


def _measure_court_score(
    points: NDArray[np.float64],
    *,
    evidence_weights: NDArray[np.float64],
    template: NDArray[np.float64],
    parameters: NDArray[np.float64],
    settings: CourtCandidateFitSettings,
    tree: cKDTree | None = None,
) -> float:
    """Measure the optimizer's whole-template weighted score at one fixed pose."""
    weights = _positive_evidence_weights(
        evidence_weights,
        point_count=len(points),
        name="court score evidence_weights",
    )
    nearest_tree = cKDTree(points) if tree is None else tree
    transformed = transform_template_2d(template, parameters)
    distances, indices = nearest_tree.query(transformed, k=1, workers=1)
    width = float(parameters[3]) * settings.score_distance_metres
    kernels = np.exp(-0.5 * np.square(np.asarray(distances) / width))
    nearest_weights = weights[np.asarray(indices, dtype=np.intp)]
    weighted_score = float(np.sum(nearest_weights * kernels) / np.sum(nearest_weights))
    return min(float(np.mean(kernels)), weighted_score)


def _optimize_center_tiles(
    evidence: _ResidualEvidenceContext,
    *,
    template: NDArray[np.float64],
    center_tiles: Sequence[_CenterTile],
    orientation_band: tuple[float, float],
    seed: int,
    settings: CourtCandidateFitSettings,
    selected: Sequence[_CourtHypothesis],
) -> tuple[tuple[_CenterTile, NDArray[np.float64], float], ...]:
    """Optimize independent tiles concurrently while retaining canonical order."""

    tiles = tuple(center_tiles)
    if not tiles:
        return ()
    per_tile_iterations = max(
        settings.optimizer_population_size,
        math.ceil(settings.optimizer_maximum_iterations / len(tiles)),
    )

    def optimize_with_budget(
        center_tile: _CenterTile,
    ) -> tuple[_CenterTile, NDArray[np.float64], float]:
        search_bounds = [
            center_tile.u_bounds,
            center_tile.v_bounds,
            orientation_band,
            (
                settings.minimum_nht_scene_units_per_metre,
                settings.maximum_nht_scene_units_per_metre,
            ),
        ]
        parameters, measured_score = _optimize_court(
            evidence.points,
            evidence_weights=evidence.evidence_weights,
            template=template,
            bounds=search_bounds,
            seed=_proposal_branch_seed(
                seed,
                selected=selected,
                orientation_band=orientation_band,
                center_tile=center_tile,
            ),
            settings=settings,
            selected=selected,
            maximum_iterations=per_tile_iterations,
            polish=False,
            evidence_context=evidence,
        )
        return center_tile, parameters, measured_score

    worker_count = min(_MAXIMUM_TILE_OPTIMIZER_WORKERS, len(tiles))
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        return tuple(executor.map(optimize_with_budget, tiles))


def _optimize_court(
    points: NDArray[np.float64],
    *,
    evidence_weights: NDArray[np.float64],
    template: NDArray[np.float64],
    bounds: Sequence[tuple[float, float]],
    seed: int,
    settings: CourtCandidateFitSettings,
    fixed_scale: float | None = None,
    center_limit: tuple[NDArray[np.float64], float] | None = None,
    selected: Sequence[_CourtHypothesis] = (),
    maximum_iterations: int | None = None,
    polish: bool = True,
    evidence_context: _ResidualEvidenceContext | None = None,
    initial_parameters: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], float]:
    """Optimize the lower of whole-template and confidence-weighted coverage."""
    weights = _positive_evidence_weights(
        evidence_weights,
        point_count=len(points),
        name="optimizer evidence_weights",
    )
    if evidence_context is None:
        tree = cKDTree(points)
    else:
        if points is not evidence_context.points:
            raise ValueError(
                "Prepared residual evidence must be passed with its exact point view."
            )
        if evidence_weights is not evidence_context.evidence_weights:
            raise ValueError(
                "Prepared residual evidence must be passed with its exact weight view."
            )
        tree = evidence_context.nearest_tree

    def scores(values: NDArray[np.float64]) -> NDArray[np.float64]:
        population = np.asarray(values, dtype=np.float64)
        if population.ndim != 2:
            raise ValueError("Optimizer population must be a two-dimensional array.")
        if fixed_scale is None:
            parameters = population
        else:
            parameters = np.column_stack(
                (population, np.full(len(population), fixed_scale, dtype=np.float64))
            )
        valid: NDArray[np.bool_] = np.ones(len(parameters), dtype=np.bool_)
        if center_limit is not None:
            center, maximum_distance = center_limit
            valid &= (
                np.linalg.norm(parameters[:, :2] - center, axis=1) <= maximum_distance
            )
        if fixed_scale is None and selected:
            valid &= np.asarray(
                [
                    _native_parameters_topology_compatible(
                        item,
                        selected=selected,
                        settings=settings,
                    )
                    for item in parameters
                ],
                dtype=np.bool_,
            )
        result: NDArray[np.float64] = np.zeros(len(parameters), dtype=np.float64)
        if not np.any(valid):
            return result
        active = parameters[valid]
        cosine = np.cos(active[:, 2])[:, None]
        sine = np.sin(active[:, 2])[:, None]
        template_x = template[:, 0][None, :]
        template_y = template[:, 1][None, :]
        transformed_x = (template_x * cosine - template_y * sine) * active[
            :, 3, None
        ] + active[:, 0, None]
        transformed_y = (template_x * sine + template_y * cosine) * active[
            :, 3, None
        ] + active[:, 1, None]
        transformed = np.stack((transformed_x, transformed_y), axis=2)
        distances, indices = tree.query(
            transformed.reshape(-1, 2),
            k=1,
            workers=1,
        )
        distance_matrix = np.asarray(distances, dtype=np.float64).reshape(
            len(active), len(template)
        )
        widths = active[:, 3] * settings.score_distance_metres
        kernels = np.exp(-0.5 * np.square(distance_matrix / widths[:, None]))
        nearest_weights = weights[
            np.asarray(indices, dtype=np.intp).reshape(len(active), len(template))
        ]
        weighted_scores = np.sum(nearest_weights * kernels, axis=1) / np.sum(
            nearest_weights,
            axis=1,
        )
        result[valid] = np.minimum(np.mean(kernels, axis=1), weighted_scores)
        return result

    def score(values: NDArray[np.float64]) -> float:
        return float(scores(np.asarray(values, dtype=np.float64)[None, :])[0])

    def objective(values: NDArray[np.float64]) -> float | NDArray[np.float64]:
        population = np.asarray(values, dtype=np.float64)
        if population.ndim == 1:
            return -score(population)
        if population.shape[0] == len(bounds):
            population = population.T
        return -scores(population)

    initial = None
    if initial_parameters is not None:
        initial = np.asarray(initial_parameters, dtype=np.float64)
        if initial.shape != (len(bounds),) or not np.isfinite(initial).all():
            raise ValueError(
                "Optimizer initial_parameters must be one finite value per bound."
            )
        if any(
            value < lower - 1.0e-12 or value > upper + 1.0e-12
            for value, (lower, upper) in zip(initial, bounds, strict=True)
        ):
            raise ValueError("Optimizer initial_parameters must lie within bounds.")
        initial = np.clip(
            initial,
            np.asarray(
                [np.nextafter(lower, upper) for lower, upper in bounds],
                dtype=np.float64,
            ),
            np.asarray(
                [np.nextafter(upper, lower) for lower, upper in bounds],
                dtype=np.float64,
            ),
        )

    result = differential_evolution(
        objective,
        bounds,
        seed=seed,
        maxiter=(
            settings.optimizer_maximum_iterations
            if maximum_iterations is None
            else maximum_iterations
        ),
        popsize=settings.optimizer_population_size,
        tol=settings.optimizer_tolerance,
        polish=polish,
        workers=1,
        updating="deferred",
        vectorized=True,
        x0=initial,
    )
    optimized = np.asarray(result.x, dtype=np.float64)
    if initial is not None and score(initial) > score(optimized):
        optimized = initial
    return optimized, score(optimized)


def _proposal_branch_seed(
    seed: int,
    *,
    selected: Sequence[_CourtHypothesis],
    orientation_band: tuple[float, float],
    center_tile: _CenterTile,
) -> int:
    """Tie an optimizer seed to geometry, independent of branch iteration order."""
    value = seed & 0xFFFFFFFF
    tokens = [
        coordinate
        for item in selected
        for coordinate in (
            *item.native_center_uv,
            item.native_orientation_radians,
            item.native_nht_scene_units_per_metre,
        )
    ]
    tokens.extend(orientation_band)
    tokens.extend(
        tile_endpoint
        for tile_bounds in (center_tile.u_bounds, center_tile.v_bounds)
        for tile_endpoint in tile_bounds
    )
    for coordinate in tokens:
        token = int(round((coordinate + 4.0 * math.pi) * 1.0e12))
        value = (value * 1_664_525 + token + 1_013_904_223) & 0xFFFFFFFF
    return value
