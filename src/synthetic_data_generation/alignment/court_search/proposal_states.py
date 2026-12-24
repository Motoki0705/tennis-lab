"""Proposals, bounded-search states and their deterministic ranking."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from src.synthetic_data_generation.alignment.court_search.hypotheses import (
    _CourtHypothesis,
    _hypothesis_sort_key,
)


@dataclass(frozen=True, slots=True)
class _NativeProposal:
    """One orientation-band optimum over the current residual evidence."""

    parameters: NDArray[np.float64]
    measured_score: float
    orientation_band_radians: tuple[float, float]
    residual_point_count: int


@dataclass(frozen=True, slots=True)
class _ProposalSearchState:
    """One bounded search branch with its own residual and topology."""

    selected: tuple[_CourtHypothesis, ...]
    residual: NDArray[np.float64]
    residual_evidence_weights: NDArray[np.float64]
    explained_evidence_fractions: tuple[float, ...]
    orientation_band_indices: tuple[int, ...]
    center_tile_indices: tuple[int, ...]


class _ProposalBranchState(Protocol):
    """Structural branch metadata needed for deterministic full refinement."""

    @property
    def selected(self) -> tuple[_CourtHypothesis, ...]: ...

    @property
    def explained_evidence_fractions(self) -> tuple[float, ...]: ...

    @property
    def orientation_band_indices(self) -> tuple[int, ...]: ...

    @property
    def center_tile_indices(self) -> tuple[int, ...]: ...


@dataclass(frozen=True, slots=True)
class _ProposalFrontierSnapshot:
    """Compact frontier history without duplicated residual point arrays."""

    selected: tuple[_CourtHypothesis, ...]
    explained_evidence_fractions: tuple[float, ...]
    orientation_band_indices: tuple[int, ...]
    center_tile_indices: tuple[int, ...]
    residual_point_count: int
    residual_evidence_sum: float


@dataclass(frozen=True, slots=True)
class _RefinedCompleteState:
    """One ranked complete state after native and common-scale refinement."""

    hypotheses: tuple[_CourtHypothesis, ...]
    selected_proposals: tuple[_CourtHypothesis, ...]
    native_refined: tuple[_CourtHypothesis, ...]
    common_scale: float
    maximum_scale_deviation: float
    explained_evidence_fractions: tuple[float, ...]
    residual: NDArray[np.float64]
    residual_evidence_weights: NDArray[np.float64]
    selected_orientation_band_indices: tuple[int, ...]
    selected_center_tile_indices: tuple[int, ...]
    native_score_sum: float


@dataclass(frozen=True, slots=True)
class _TiledProposal:
    """One feasible native optimum with deterministic basin ownership."""

    proposal: _NativeProposal
    orientation_band_index: int
    center_tile_index: int


def _deduplicate_tiled_proposals(
    proposals: Sequence[_TiledProposal],
    *,
    center_tolerance: float,
) -> tuple[tuple[_TiledProposal, ...], int]:
    """Remove only numerically equivalent adjacent-boundary optima."""
    ordered = sorted(
        proposals,
        key=lambda item: (
            _proposal_sort_key(item.proposal),
            item.orientation_band_index,
            item.center_tile_index,
        ),
    )
    retained: list[_TiledProposal] = []
    duplicate_count = 0
    for item in ordered:
        values = item.proposal.parameters
        duplicate = False
        for existing in retained:
            existing_values = existing.proposal.parameters
            center_distance = float(np.linalg.norm(values[:2] - existing_values[:2]))
            orientation_difference = abs(
                (float(values[2] - existing_values[2]) + math.pi / 2.0) % math.pi
                - math.pi / 2.0
            )
            scale_difference = abs(float(values[3] / existing_values[3] - 1.0))
            if (
                center_distance <= center_tolerance
                and orientation_difference <= 1.0e-9
                and scale_difference <= 1.0e-9
            ):
                duplicate = True
                break
        if duplicate:
            duplicate_count += 1
        else:
            retained.append(item)
    return tuple(retained), duplicate_count


def _proposal_frontier_snapshot(
    state: _ProposalSearchState,
) -> _ProposalFrontierSnapshot:
    """Retain only bounded ranking/refinement metadata for one completed layer."""
    return _ProposalFrontierSnapshot(
        selected=state.selected,
        explained_evidence_fractions=state.explained_evidence_fractions,
        orientation_band_indices=state.orientation_band_indices,
        center_tile_indices=state.center_tile_indices,
        residual_point_count=len(state.residual),
        residual_evidence_sum=float(np.sum(state.residual_evidence_weights)),
    )


def _proposal_state_sort_key(
    state: _ProposalSearchState,
) -> tuple[
    float,
    int,
    float,
    tuple[int, ...],
    tuple[int, ...],
    tuple[tuple[float, float, float, float, float], ...],
]:
    """Rank bounded-beam states by weighted explanation and native support."""
    return (
        float(np.sum(state.residual_evidence_weights)),
        len(state.residual),
        -float(sum(item.native_template_score for item in state.selected)),
        state.orientation_band_indices,
        state.center_tile_indices,
        tuple(_hypothesis_sort_key(item) for item in state.selected),
    )


def _complete_proposal_state_sort_key(
    value: tuple[_ProposalFrontierSnapshot, float, float, float, int, float],
) -> tuple[
    float,
    int,
    float,
    tuple[tuple[float, float, float, float, float], ...],
    tuple[int, ...],
    tuple[int, ...],
]:
    """Rank feasible complete sets by explained evidence, then native score."""
    (
        state,
        _common_scale,
        _maximum_deviation,
        explained_evidence,
        explained_count,
        native_score_sum,
    ) = value
    return (
        -explained_evidence,
        -explained_count,
        -native_score_sum,
        tuple(sorted(_hypothesis_sort_key(item) for item in state.selected)),
        state.orientation_band_indices,
        state.center_tile_indices,
    )


def _proposal_sort_key(
    proposal: _NativeProposal,
) -> tuple[float, float, float, float, float]:
    parameters = proposal.parameters
    return (
        -proposal.measured_score,
        float(parameters[0]),
        float(parameters[1]),
        float(parameters[2]),
        float(parameters[3]),
    )
