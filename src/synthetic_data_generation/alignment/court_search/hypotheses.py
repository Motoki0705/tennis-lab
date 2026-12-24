"""Court hypotheses and the snapshots kept from fitting them."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class _CourtHypothesis:
    candidate_id: str
    center_uv: tuple[float, float]
    orientation_radians: float
    nht_scene_units_per_metre: float
    template_score: float
    native_nht_scene_units_per_metre: float
    native_template_score: float
    native_center_uv: tuple[float, float]
    native_orientation_radians: float
    common_scale_refit_center_displacement_metres: float
    maximum_common_scale_refit_center_displacement_metres: float
    proposal_orientation_band_radians: tuple[float, float]
    proposal_residual_point_count_before_suppression: int
    proposal_residual_point_count_after_suppression: int
    lattice_assisted_boundary: bool = False


@dataclass(frozen=True, slots=True)
class _CourtFitTrace:
    """Read-only snapshots collected after selection decisions are complete."""

    selected_proposals: tuple[_CourtHypothesis, ...]
    native_refined: tuple[_CourtHypothesis, ...]
    common_scale_refitted: tuple[_CourtHypothesis, ...]
    orientation_band_indices: tuple[int, ...]
    center_tile_indices: tuple[int, ...]


def _hypothesis_sort_key(
    hypothesis: _CourtHypothesis,
) -> tuple[float, float, float, float, float]:
    return (
        -hypothesis.native_template_score,
        hypothesis.native_center_uv[0],
        hypothesis.native_center_uv[1],
        hypothesis.orientation_radians,
        hypothesis.native_nht_scene_units_per_metre,
    )


def _rename_hypothesis(
    hypothesis: _CourtHypothesis,
    *,
    candidate_id: str,
) -> _CourtHypothesis:
    """Attach the final canonical ID without changing optimizer state."""
    return _CourtHypothesis(
        candidate_id=candidate_id,
        center_uv=hypothesis.center_uv,
        orientation_radians=hypothesis.orientation_radians,
        nht_scene_units_per_metre=hypothesis.nht_scene_units_per_metre,
        template_score=hypothesis.template_score,
        native_nht_scene_units_per_metre=(hypothesis.native_nht_scene_units_per_metre),
        native_template_score=hypothesis.native_template_score,
        native_center_uv=hypothesis.native_center_uv,
        native_orientation_radians=hypothesis.native_orientation_radians,
        common_scale_refit_center_displacement_metres=(
            hypothesis.common_scale_refit_center_displacement_metres
        ),
        maximum_common_scale_refit_center_displacement_metres=(
            hypothesis.maximum_common_scale_refit_center_displacement_metres
        ),
        proposal_orientation_band_radians=(
            hypothesis.proposal_orientation_band_radians
        ),
        proposal_residual_point_count_before_suppression=(
            hypothesis.proposal_residual_point_count_before_suppression
        ),
        proposal_residual_point_count_after_suppression=(
            hypothesis.proposal_residual_point_count_after_suppression
        ),
    )
