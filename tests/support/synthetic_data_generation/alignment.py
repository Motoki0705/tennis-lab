"""Synthetic measured alignment settings for unit and integration tests."""

from __future__ import annotations

from pathlib import Path

from src.synthetic_data_generation.alignment.settings import (
    AlignmentEvidenceSettings,
    CorrespondenceSettings,
    CourtCandidateFitSettings,
    CourtLineModelSettings,
    GroundPlaneSettings,
    LineProjectionSettings,
)


def alignment_settings(tmp_path: Path) -> AlignmentEvidenceSettings:
    return AlignmentEvidenceSettings(
        seed=42,
        fit_fraction=2.0 / 3.0,
        holdout_fraction=1.0 / 3.0,
        minimum_fit_cameras=2,
        minimum_holdout_cameras=1,
        camera_prefix_count=3,
        line_model=CourtLineModelSettings(
            checkpoint_path=(tmp_path / "line.ckpt").resolve(),
            device="cpu",
            probability_threshold=0.5,
            maximum_selected_pixels_per_camera=100,
        ),
        ground_plane=GroundPlaneSettings(
            footprint_quantile=0.0,
            footprint_margin=1.0,
            minimum_camera_height=0.1,
            maximum_camera_height=2.0,
            histogram_bin_width=0.1,
            candidate_half_width=0.2,
            ransac_threshold=0.1,
            refine_threshold=0.1,
            ransac_iterations=10,
            ransac_sample_limit=4,
            refine_iterations=1,
            minimum_candidate_points=3,
            minimum_support_points=3,
            minimum_normal_up_cosine=0.9,
            minimum_positive_camera_fraction=0.5,
            support_bounds_quantile=0.0,
        ),
        projection=LineProjectionSettings(
            minimum_ray_plane_cosine=0.01,
            maximum_ray_distance=10.0,
            bounds_margin=1.0,
            proximity_scale=0.35,
            proximity_power=2.0,
            grid_spacing=0.25,
            minimum_projected_points_per_camera=3,
        ),
        candidate_fit=CourtCandidateFitSettings(
            maximum_candidate_count=4,
            maximum_retained_state_count=8,
            minimum_explained_evidence_fraction=0.05,
            samples_per_metre=2.0,
            minimum_nht_scene_units_per_metre=0.05,
            maximum_nht_scene_units_per_metre=0.1,
            orientation_minimum_radians=-0.5,
            orientation_maximum_radians=0.5,
            score_distance_metres=0.25,
            minimum_template_score=0.1,
            family_orientation_tolerance_radians=0.1,
            family_scale_relative_tolerance=0.1,
            minimum_center_separation_metres=10.97,
            optimizer_maximum_iterations=2,
            optimizer_population_size=2,
            optimizer_tolerance=1.0e-4,
            maximum_fit_points=100,
            common_scale_relative_tolerance=0.1,
            scale_bound_margin_relative=0.01,
            evidence_assignment_distance_metres=0.35,
            whole_template_inlier_distance_metres=0.3,
            minimum_whole_template_inlier_fraction=0.6,
            maximum_whole_template_q95_error_metres=1.5,
            minimum_semantic_segment_inlier_fraction=0.5,
            maximum_court_footprint_overlap_fraction=1.0e-9,
        ),
        correspondences=CorrespondenceSettings(
            maximum_match_distance_metres=0.25,
            maximum_correspondences_per_camera=20,
            minimum_correspondences_per_camera=3,
        ),
    )
