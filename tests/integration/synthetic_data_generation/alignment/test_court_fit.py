"""Fit, assign and validate two complete courts against cluttered observations."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.synthetic_data_generation.alignment.candidate_evidence import (
    _assign_candidate_evidence,
)
from src.synthetic_data_generation.alignment.court_search.proposal_search import (
    _fit_court_hypotheses,
)
from src.synthetic_data_generation.alignment.ground_plane import _GroundPlane
from src.synthetic_data_generation.alignment.line_projection import (
    _ProjectedLineEvidence,
)
from src.synthetic_data_generation.alignment.whole_court import (
    evaluate_court_topology,
    evaluate_whole_template,
    sample_court_line_template,
    transform_template_2d,
)
from src.synthetic_data_generation.scene_contract import RigidTransform
from tests.support.synthetic_data_generation.alignment import (
    alignment_settings as _settings,
)


def test_two_side_by_side_courts_are_deterministic_under_clutter(
    tmp_path: Path,
) -> None:
    settings = replace(
        _settings(tmp_path).candidate_fit,
        maximum_candidate_count=4,
        samples_per_metre=2.0,
        minimum_nht_scene_units_per_metre=0.8,
        maximum_nht_scene_units_per_metre=1.2,
        orientation_minimum_radians=-0.3,
        orientation_maximum_radians=0.3,
        score_distance_metres=0.2,
        minimum_template_score=0.35,
        family_orientation_tolerance_radians=0.15,
        family_scale_relative_tolerance=0.15,
        optimizer_maximum_iterations=70,
        optimizer_population_size=8,
        maximum_fit_points=10_000,
        common_scale_relative_tolerance=0.07,
        scale_bound_margin_relative=0.005,
        evidence_assignment_distance_metres=0.3,
    )
    template = sample_court_line_template(settings.samples_per_metre)
    rng = np.random.default_rng(19)
    first = transform_template_2d(template, np.asarray((-8.0, 0.0, 0.04, 1.0)))
    second = transform_template_2d(template, np.asarray((8.0, 0.0, 0.04, 1.0)))
    observed = np.concatenate(
        (
            first + rng.normal(scale=0.01, size=first.shape),
            second + rng.normal(scale=0.01, size=second.shape),
            rng.uniform((-20.0, -15.0), (20.0, 15.0), size=(100, 2)),
        )
    )

    first_run = _fit_court_hypotheses(
        observed,
        evidence_weights=np.ones(len(observed), dtype=np.float64),
        bounds=(-20.0, 20.0, -15.0, 15.0),
        seed=42,
        settings=settings,
    )
    second_run = _fit_court_hypotheses(
        observed,
        evidence_weights=np.ones(len(observed), dtype=np.float64),
        bounds=(-20.0, 20.0, -15.0, 15.0),
        seed=42,
        settings=settings,
    )

    hypotheses, common_scale, maximum_deviation, proposal_search, trace = first_run
    assert first_run == second_run
    assert trace.common_scale_refitted == hypotheses
    assert common_scale == pytest.approx(1.0, abs=0.03)
    assert maximum_deviation < settings.common_scale_relative_tolerance
    assert proposal_search.feasible_complete_state_count >= 1
    centers = np.asarray([item.center_uv for item in hypotheses])
    assert np.linalg.norm(centers[0] - centers[1]) > 15.0
    assert sorted(centers[:, 0]) == pytest.approx([-8.0, 8.0], abs=0.15)
    plane = _GroundPlane(
        normal=np.asarray((0.0, 0.0, 1.0)),
        offset=0.0,
        origin=np.zeros(3, dtype=np.float64),
        basis_u=np.asarray((1.0, 0.0, 0.0)),
        basis_v=np.asarray((0.0, 1.0, 0.0)),
        support_uv_bounds=(-20.0, 20.0, -15.0, 15.0),
    )
    observed_3d = np.column_stack((observed, np.zeros(len(observed))))
    projected = {
        "camera-0": _ProjectedLineEvidence(
            points_nht_scene=observed_3d,
            points_uv=observed,
            probabilities=np.ones(len(observed), dtype=np.float32),
            proximity_weights=np.ones(len(observed), dtype=np.float64),
            selected_line_pixel_count=len(observed),
        )
    }
    first_assignment = _assign_candidate_evidence(
        hypotheses,
        plane=plane,
        projected_by_camera=projected,
        settings=settings,
    )
    second_assignment = _assign_candidate_evidence(
        hypotheses,
        plane=plane,
        projected_by_camera=projected,
        settings=settings,
    )
    for candidate_id in first_assignment:
        np.testing.assert_array_equal(
            first_assignment[candidate_id]["camera-0"],
            second_assignment[candidate_id]["camera-0"],
        )
    transforms: list[tuple[str, RigidTransform]] = []
    for hypothesis in hypotheses:
        cosine = np.cos(hypothesis.orientation_radians)
        sine = np.sin(hypothesis.orientation_radians)
        matrix = np.eye(4, dtype=np.float64)
        matrix[:2, :2] = ((cosine, -sine), (sine, cosine))
        matrix[:2, 3] = np.asarray(hypothesis.center_uv) / common_scale
        transform = RigidTransform.from_matrix(matrix)
        transforms.append((hypothesis.candidate_id, transform))
        metrics = evaluate_whole_template(
            scene_from_court=transform,
            measured_points_scene=observed_3d / common_scale,
            settings=settings.whole_court_evidence(
                required_court_count=2,
                minimum_matches_per_offset_level=3,
            ),
        )
        assert all(
            metrics.threshold_checks(
                settings.whole_court_evidence(
                    required_court_count=2,
                    minimum_matches_per_offset_level=3,
                )
            ).values()
        )
    topology = evaluate_court_topology(transforms)
    assert len(topology) == 1
    assert all(
        topology[0]
        .threshold_checks(
            settings.whole_court_evidence(
                required_court_count=2,
                minimum_matches_per_offset_level=3,
            )
        )
        .values()
    )
