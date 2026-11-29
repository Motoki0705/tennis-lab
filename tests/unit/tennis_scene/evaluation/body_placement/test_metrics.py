from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.evaluation.body_placement.metrics import (
    InputSupport,
    coverage,
    excluded_reprojection,
    first_missing,
    missing_counts,
)
from src.tennis_scene.pipeline.components.player_reconstruction import (
    ReconstructedPlayers,
)
from src.tennis_scene.pipeline.observation_types import GroupedObservations
from src.utils.geometry.triangulation import PinholeCamera


def test_first_missing_uses_per_player_prerequisites_and_exclusive_time_priority() -> (
    None
):
    observed = np.array(
        [[True, False, True, True, True], [True, True, True, True, True]]
    )
    segments = np.array([[0, -1, 1, 1, 1], [0, 0, -1, 1, 1]])
    has_rep_cam = np.array(
        [[True, False, True, True, True], [True, True, True, True, True]]
    )
    support = InputSupport(
        observed, has_rep_cam, segments, np.array([0, 1]), np.ones((2, 5, 17)), 5
    )
    root = np.array(
        [[True, False, True, True, True], [True, False, False, False, True]]
    )
    mesh = root.copy()
    mesh[0, 2] = False
    reasons = np.array([[0, 1, 0, 0, 0], [0, 105, 1, 6, 0]], np.uint8)
    placed = ReconstructedPlayers(
        np.zeros((2, 5, 3), np.float32),
        np.zeros((2, 5), np.float32),
        root,
        root.copy(),
        mesh,
        np.zeros((2, 5, 63), np.float32),
        np.zeros((2, 5, 3), np.float32),
        np.zeros((2, 10), np.float32),
        None,
        reasons,
        np.zeros((2, 5), np.float32),
        {},
    )
    failures = missing_counts(first_missing(placed, support))
    assert failures["times_any_missing"] == 3
    assert failures["times_multiple_reasons"] == 2
    assert failures["by_reason"]["solver_failed"]["player_frames"] == 1
    assert failures["by_reason"]["solver_failed"]["times_exclusive"] == 0
    assert failures["by_reason"]["mesh_reprojection"]["times_any_player"] == 1
    assert (
        failures["by_reason"]["no_body_sampling_or_selection"]["times_exclusive"] == 1
    )
    reference_mesh = mesh.copy()
    reference_mesh[0, 0] = False
    reference_mesh[0, 2] = True
    report = coverage(
        placed,
        support,
        baseline=replace(
            placed,
            smpl_valid=reference_mesh,
            root_reasons=np.where(reasons == 6, 0, reasons).astype(np.uint8),
        ),
    )
    assert report["validity"]["root"]["common_support_times"] == 3
    assert report["validity"]["mesh"]["missing_player_run_frames"]["max"] == 3
    assert report["validity"]["mesh"]["recovered_player_frames"] == 1
    assert report["validity"]["mesh"]["newly_missing_player_frames"] == 1
    assert report["excessive_root_speed_times"] == 1


def test_reprojection_excludes_source_and_any_explicitly_used_observation() -> None:
    k = np.diag([40.0, 40.0, 1.0])
    cameras = tuple(
        PinholeCamera(f"cam{v}", k, np.eye(3), np.zeros(3)) for v in range(3)
    )
    joints = np.broadcast_to([1.0, 2.0, 4.0], (1, 1, 17, 3))
    visible: NDArray[np.bool_] = np.zeros((1, 3, 1, 17), bool)
    visible[..., :3] = True
    uv = np.broadcast_to([16.0, 28.0], (*visible.shape, 2)).astype(np.float32)
    grouped = GroupedObservations(
        np.array([0]),
        uv,
        visible.astype(np.float32),
        visible,
        np.zeros((1, 3, 1), np.int64),
    )
    inliers = np.zeros_like(visible)
    inliers[:, 1, :, 0] = True
    fit_2d = np.zeros_like(visible)
    fit_2d[:, 1, :, 1] = True
    present: NDArray[np.bool_] = np.ones((1, 1), bool)
    support = InputSupport(
        present,
        present,
        np.zeros((1, 1), np.int64),
        np.array([0]),
        np.ones((1, 1, 17)),
        5,
    )
    report = excluded_reprojection(
        joints, present, grouped, cameras, inliers, support, fit_2d=fit_2d
    )["per_camera"]
    assert report["cam0"]["joint_excluded"]["eligible_points"] == 0
    assert report["cam1"]["joint_excluded"]["eligible_points"] == 1
    assert report["cam1"]["frame_excluded"]["eligible_points"] == 0
    assert report["cam2"]["frame_excluded"]["residual_px"]["count"] == 3
    assert report["cam2"]["frame_excluded"]["residual_px"]["median"] == 10
