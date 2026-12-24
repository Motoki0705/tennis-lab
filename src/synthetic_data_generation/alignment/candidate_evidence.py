"""Assign projected line points to courts and build their correspondences."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from src.synthetic_data_generation.alignment.camera_selection import _even_indices
from src.synthetic_data_generation.alignment.contracts import (
    CandidateEvidence,
    CorrespondenceSet,
    MetricSceneAdapter,
)
from src.synthetic_data_generation.alignment.court_search.hypotheses import (
    _CourtHypothesis,
)
from src.synthetic_data_generation.alignment.ground_plane import _GroundPlane
from src.synthetic_data_generation.alignment.line_projection import (
    _ProjectedLineEvidence,
)
from src.synthetic_data_generation.alignment.settings import (
    AlignmentEvidenceSettings,
    CourtCandidateFitSettings,
)
from src.synthetic_data_generation.alignment.whole_court import (
    sample_court_line_template,
    transform_template_2d,
)
from src.synthetic_data_generation.scene_contract import SceneCamera


def _assign_candidate_evidence(
    hypotheses: tuple[_CourtHypothesis, ...],
    *,
    plane: _GroundPlane,
    projected_by_camera: Mapping[str, _ProjectedLineEvidence],
    settings: CourtCandidateFitSettings,
) -> dict[str, dict[str, NDArray[np.float64]]]:
    """Assign measured points to every compatible fixed-scale court."""
    template = sample_court_line_template(settings.samples_per_metre)
    predicted = tuple(
        plane.from_uv(
            transform_template_2d(
                template,
                np.asarray(
                    (
                        hypothesis.center_uv[0],
                        hypothesis.center_uv[1],
                        hypothesis.orientation_radians,
                        hypothesis.nht_scene_units_per_metre,
                    ),
                    dtype=np.float64,
                ),
            )
        )
        for hypothesis in hypotheses
    )
    trees = tuple(cKDTree(points) for points in predicted)
    maximum_distance = (
        hypotheses[0].nht_scene_units_per_metre
        * settings.evidence_assignment_distance_metres
    )
    assigned: dict[str, dict[str, NDArray[np.float64]]] = {
        hypothesis.candidate_id: {} for hypothesis in hypotheses
    }
    for camera_id, evidence in projected_by_camera.items():
        observed = evidence.points_nht_scene
        distances = np.column_stack(
            [tree.query(observed, k=1, workers=1)[0] for tree in trees]
        )
        for index, hypothesis in enumerate(hypotheses):
            # Exactly adjacent regulation courts share one sideline. That line
            # is semantically owned by both courts; exclusive argmin ownership
            # makes the later candidate lose required identifiability evidence.
            mask = distances[:, index] <= maximum_distance
            assigned[hypothesis.candidate_id][camera_id] = np.asarray(
                observed[mask],
                dtype=np.float64,
            )
    return assigned


def _candidate_evidence(
    hypothesis: _CourtHypothesis,
    *,
    plane: _GroundPlane,
    metric_adapter: MetricSceneAdapter,
    fit_cameras: tuple[SceneCamera, ...],
    holdout_cameras: tuple[SceneCamera, ...],
    assigned_by_camera: Mapping[str, NDArray[np.float64]],
    settings: AlignmentEvidenceSettings,
) -> CandidateEvidence:
    return CandidateEvidence(
        court_instance_id=hypothesis.candidate_id.replace("candidate", "court"),
        candidate_id=hypothesis.candidate_id,
        fit=_candidate_correspondences(
            hypothesis,
            plane=plane,
            metric_adapter=metric_adapter,
            cameras=fit_cameras,
            assigned_by_camera=assigned_by_camera,
            settings=settings,
        ),
        holdout=_candidate_correspondences(
            hypothesis,
            plane=plane,
            metric_adapter=metric_adapter,
            cameras=holdout_cameras,
            assigned_by_camera=assigned_by_camera,
            settings=settings,
        ),
    )


def _candidate_correspondences(
    hypothesis: _CourtHypothesis,
    *,
    plane: _GroundPlane,
    metric_adapter: MetricSceneAdapter,
    cameras: tuple[SceneCamera, ...],
    assigned_by_camera: Mapping[str, NDArray[np.float64]],
    settings: AlignmentEvidenceSettings,
) -> CorrespondenceSet:
    """Build one declared partition without consulting the other partition."""
    template = sample_court_line_template(settings.candidate_fit.samples_per_metre)
    points_court = np.column_stack((template, np.zeros(len(template))))
    parameters = np.asarray(
        (
            hypothesis.center_uv[0],
            hypothesis.center_uv[1],
            hypothesis.orientation_radians,
            hypothesis.nht_scene_units_per_metre,
        ),
        dtype=np.float64,
    )
    predicted_nht = plane.from_uv(transform_template_2d(template, parameters))
    court_parts: list[NDArray[np.float64]] = []
    metric_parts: list[NDArray[np.float64]] = []
    camera_ids: list[str] = []
    maximum_distance_nht = (
        settings.correspondences.maximum_match_distance_metres
        * metric_adapter.nht_scene_units_per_metre
    )
    predicted_tree = cKDTree(predicted_nht)
    for camera in cameras:
        observed_nht = assigned_by_camera[camera.camera_id]
        if len(observed_nht) == 0:
            continue
        distances, template_indices = predicted_tree.query(
            observed_nht,
            k=1,
            workers=1,
        )
        matched = np.flatnonzero(distances <= maximum_distance_nht)
        if len(matched) > settings.correspondences.maximum_correspondences_per_camera:
            positions = _even_indices(
                len(matched),
                settings.correspondences.maximum_correspondences_per_camera,
            )
            matched = matched[np.asarray(positions, dtype=np.int64)]
        if len(matched) < settings.correspondences.minimum_correspondences_per_camera:
            continue
        observed = observed_nht[matched]
        matched_template = np.asarray(template_indices[matched], dtype=np.int64)
        court_parts.append(points_court[matched_template])
        metric_parts.append(metric_adapter.metric_from_nht_points(observed))
        camera_ids.extend([camera.camera_id] * len(matched))
    if not court_parts:
        raise ValueError(
            f"Candidate {hypothesis.candidate_id!r} has no camera with the required "
            "uniquely assigned measured line correspondences in this partition."
        )
    return CorrespondenceSet(
        points_court=np.concatenate(court_parts),
        points_scene=np.concatenate(metric_parts),
        camera_ids=tuple(camera_ids),
    )
