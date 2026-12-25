"""Orientation bands, center tiles and resource bounds of the court search."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.synthetic_data_generation.alignment.court_search.hypotheses import (
    _CourtHypothesis,
)
from src.synthetic_data_generation.alignment.court_search.residual_evidence import (
    _ResidualEvidenceContext,
)
from src.synthetic_data_generation.alignment.settings import CourtCandidateFitSettings

_MAXIMUM_ORIENTATION_BAND_COUNT = 2
_REFERENCE_CENTER_TILE_COUNT = 64
_MAXIMUM_BRANCH_FACTOR = _MAXIMUM_ORIENTATION_BAND_COUNT * _REFERENCE_CENTER_TILE_COUNT
_MAXIMUM_CENTER_TILE_COUNT = _MAXIMUM_BRANCH_FACTOR
_MAXIMUM_RETAINED_PROPOSAL_STATE_COUNT = 128
_MAXIMUM_RESIDUAL_STATE_COUNT = 1024
_MAXIMUM_TILE_STATE_COUNT = _MAXIMUM_BRANCH_FACTOR * _MAXIMUM_RESIDUAL_STATE_COUNT


@dataclass(frozen=True, slots=True)
class _ProposalResourceBounds:
    """Exact combinatorial bounds for one configured tiled proposal search."""

    branch_factor: int
    maximum_tile_state_count: int
    maximum_residual_state_count: int


@dataclass(frozen=True, slots=True)
class _CenterTile:
    """One exact half-open 2-D center tile; final-axis tiles own the upper edge."""

    flat_index: int
    u_index: int
    v_index: int
    u_bounds: tuple[float, float]
    v_bounds: tuple[float, float]
    logical_u_upper: float
    logical_v_upper: float


def _orientation_search_bands(
    settings: CourtCandidateFitSettings,
) -> tuple[tuple[float, float], ...]:
    """Partition the configured orientation domain into <=pi/2 basins."""
    bands: list[tuple[float, float]] = []
    lower = settings.orientation_minimum_radians
    maximum = settings.orientation_maximum_radians
    while lower < maximum - 1.0e-12:
        upper = min(maximum, lower + math.pi / 2.0)
        bands.append((lower, upper))
        lower = upper
    if not bands:
        raise ValueError("Orientation search produced no non-empty bands.")
    return tuple(bands)


def _proposal_search_resource_bounds(
    *,
    maximum_candidate_count: int,
    maximum_retained_state_count: int,
    orientation_band_count: int,
    center_tile_count: int,
) -> _ProposalResourceBounds:
    """Derive and enforce bounded-beam tiled-search resource limits."""
    for value, name in (
        (maximum_candidate_count, "maximum_candidate_count"),
        (maximum_retained_state_count, "maximum_retained_state_count"),
        (orientation_band_count, "orientation_band_count"),
        (center_tile_count, "center_tile_count"),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise TypeError(f"{name} must be a positive integer.")
    branch_factor = orientation_band_count * center_tile_count
    maximum_residual_states = 1 + (
        (maximum_candidate_count - 1) * maximum_retained_state_count
    )
    maximum_tile_states = maximum_residual_states * branch_factor
    configured = {
        "maximum_retained_state_count": (
            maximum_retained_state_count,
            _MAXIMUM_RETAINED_PROPOSAL_STATE_COUNT,
        ),
        "orientation_band_count": (
            orientation_band_count,
            _MAXIMUM_ORIENTATION_BAND_COUNT,
        ),
        "center_tile_count": (center_tile_count, _MAXIMUM_CENTER_TILE_COUNT),
        "branch_factor": (branch_factor, _MAXIMUM_BRANCH_FACTOR),
        "maximum_tile_state_count": (
            maximum_tile_states,
            _MAXIMUM_TILE_STATE_COUNT,
        ),
        "maximum_residual_state_count": (
            maximum_residual_states,
            _MAXIMUM_RESIDUAL_STATE_COUNT,
        ),
    }
    exceeded = {
        name: (actual, maximum)
        for name, (actual, maximum) in configured.items()
        if actual > maximum
    }
    if exceeded:
        raise ValueError(
            "Configured spatial multicourt search exceeds its bounded resource cap: "
            f"{exceeded}."
        )
    return _ProposalResourceBounds(
        branch_factor=branch_factor,
        maximum_tile_state_count=maximum_tile_states,
        maximum_residual_state_count=maximum_residual_states,
    )


def _maximum_center_tile_width_scene_units(
    settings: CourtCandidateFitSettings,
) -> float:
    """Derive a basin-isolating width from physical compatibility geometry."""
    return float(
        settings.minimum_center_separation_metres
        * settings.minimum_nht_scene_units_per_metre
        / 2.0
    )


def _center_space_tiles(
    bounds: tuple[float, float, float, float],
    *,
    maximum_width: float,
) -> tuple[_CenterTile, ...]:
    """Tile exact support bounds with deterministic half-open ownership."""
    values = np.asarray(bounds, dtype=np.float64)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError("Center support bounds must contain four finite values.")
    u_min, u_max, v_min, v_max = (float(item) for item in values)
    if u_min >= u_max or v_min >= v_max:
        raise ValueError(
            "Center support bounds must have positive two-dimensional area."
        )
    if not math.isfinite(maximum_width) or maximum_width <= 0.0:
        raise ValueError("Maximum center tile width must be positive and finite.")
    u_count = int(math.ceil((u_max - u_min) / maximum_width))
    v_count = int(math.ceil((v_max - v_min) / maximum_width))
    tile_count = u_count * v_count
    if tile_count > _MAXIMUM_CENTER_TILE_COUNT:
        raise ValueError(
            "Derived center-space tiling exceeds its resource bound: "
            f"{tile_count} > {_MAXIMUM_CENTER_TILE_COUNT}."
        )
    u_edges_list = [
        u_min + (u_max - u_min) * index / u_count for index in range(u_count + 1)
    ]
    v_edges_list = [
        v_min + (v_max - v_min) * index / v_count for index in range(v_count + 1)
    ]
    u_edges_list[-1] = u_max
    v_edges_list[-1] = v_max
    u_edges = tuple(u_edges_list)
    v_edges = tuple(v_edges_list)
    tiles: list[_CenterTile] = []
    for u_index in range(u_count):
        logical_u_upper = u_edges[u_index + 1]
        optimizer_u_upper = (
            logical_u_upper
            if u_index == u_count - 1
            else float(np.nextafter(logical_u_upper, u_edges[u_index]))
        )
        for v_index in range(v_count):
            logical_v_upper = v_edges[v_index + 1]
            optimizer_v_upper = (
                logical_v_upper
                if v_index == v_count - 1
                else float(np.nextafter(logical_v_upper, v_edges[v_index]))
            )
            tiles.append(
                _CenterTile(
                    flat_index=len(tiles),
                    u_index=u_index,
                    v_index=v_index,
                    u_bounds=(u_edges[u_index], optimizer_u_upper),
                    v_bounds=(v_edges[v_index], optimizer_v_upper),
                    logical_u_upper=logical_u_upper,
                    logical_v_upper=logical_v_upper,
                )
            )
    return tuple(tiles)


def _tile_is_geometrically_impossible(
    *,
    evidence: _ResidualEvidenceContext,
    tile: _CenterTile,
    template_relative_bounds: NDArray[np.float64],
    settings: CourtCandidateFitSettings,
    selected: Sequence[_CourtHypothesis],
) -> bool:
    """Prove a tile cannot reach the score or center-separation acceptance gates."""
    minimum_separation_scene = (
        settings.minimum_center_separation_metres
        * settings.minimum_nht_scene_units_per_metre
    )
    corners = np.asarray(
        (
            (tile.u_bounds[0], tile.v_bounds[0]),
            (tile.u_bounds[0], tile.logical_v_upper),
            (tile.logical_u_upper, tile.v_bounds[0]),
            (tile.logical_u_upper, tile.logical_v_upper),
        ),
        dtype=np.float64,
    )
    for existing in selected:
        maximum_separation = float(
            np.max(
                np.linalg.norm(
                    corners - np.asarray(existing.native_center_uv, dtype=np.float64),
                    axis=1,
                )
            )
        )
        if maximum_separation < minimum_separation_scene:
            return True

    box_minimum = template_relative_bounds[:, :2] + np.asarray(
        (tile.u_bounds[0], tile.v_bounds[0]), dtype=np.float64
    )
    box_maximum = template_relative_bounds[:, 2:] + np.asarray(
        (tile.logical_u_upper, tile.logical_v_upper), dtype=np.float64
    )
    box_centers = (box_minimum + box_maximum) / 2.0
    box_half_diagonals = np.linalg.norm((box_maximum - box_minimum) / 2.0, axis=1)
    nearest_to_centers, _indices = evidence.nearest_tree.query(
        box_centers,
        k=1,
        workers=1,
    )
    distance_lower_bounds = np.maximum(
        np.asarray(nearest_to_centers, dtype=np.float64) - box_half_diagonals,
        0.0,
    )
    maximum_score_width = (
        settings.maximum_nht_scene_units_per_metre * settings.score_distance_metres
    )
    score_upper_bound = float(
        np.mean(np.exp(-0.5 * np.square(distance_lower_bounds / maximum_score_width)))
    )
    return bool(score_upper_bound < settings.minimum_template_score)


def _template_point_relative_bounds(
    template: NDArray[np.float64],
    *,
    orientation_band: tuple[float, float],
    minimum_scale: float,
    maximum_scale: float,
) -> NDArray[np.float64]:
    """Enclose every rotated/scaled template sample exactly over one band."""
    lower, upper = orientation_band
    result: NDArray[np.float64] = np.empty((len(template), 4), dtype=np.float64)
    for index, point in enumerate(template):
        x, y = (float(item) for item in point)
        phase = math.atan2(y, x)
        angles = [lower, upper]
        for base in (-phase, math.pi / 2.0 - phase):
            minimum_k = math.ceil((lower - base) / math.pi)
            maximum_k = math.floor((upper - base) / math.pi)
            angles.extend(base + k * math.pi for k in range(minimum_k, maximum_k + 1))
        coordinates = np.asarray(
            [
                (
                    x * math.cos(angle) - y * math.sin(angle),
                    x * math.sin(angle) + y * math.cos(angle),
                )
                for angle in angles
            ],
            dtype=np.float64,
        )
        scaled = np.concatenate(
            (coordinates * minimum_scale, coordinates * maximum_scale),
            axis=0,
        )
        result[index] = (
            float(np.min(scaled[:, 0])),
            float(np.min(scaled[:, 1])),
            float(np.max(scaled[:, 0])),
            float(np.max(scaled[:, 1])),
        )
    return result
