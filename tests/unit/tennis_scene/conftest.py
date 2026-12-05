"""Small scene fixtures shared by schema, archive and visualization tests."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.schema import SceneResult
from src.utils.geometry.triangulation import PointRejection


@pytest.fixture
def v2_scene() -> SceneResult:
    """Two views, one player, valid origins at frame 0 and missing frame 1."""
    frames = 3
    player_valid = np.array([[True, False, True]])
    joints_vis: NDArray[np.bool_] = np.zeros((1, frames, 17), bool)
    joints_vis[0, [0, 2]] = True
    position: NDArray[np.float32] = np.zeros((1, frames, 3), np.float32)
    position[0, 2] = [1.1, 2.0, 0.9]
    joints: NDArray[np.float32] = np.zeros((1, frames, 17, 3), np.float32)
    joints[0, 2] = 1.0
    vertices: NDArray[np.float32] = np.zeros((1, frames, 5, 3), np.float32)
    vertices[0, 0] = 1.0
    return SceneResult(
        num_frames=frames,
        fps=30.0,
        width=640,
        height=360,
        court_kp=np.zeros((2, frames, 14, 2), np.float32),
        court_vis=np.ones((2, frames, 14), np.float32),
        player_position=position,
        player_yaw=np.zeros((1, frames), np.float32),
        smpl_body_pose=np.zeros((1, frames, 63), np.float32),
        smpl_global_orient=np.zeros((1, frames, 3), np.float32),
        smpl_betas=np.zeros((1, 10), np.float32),
        smpl_vertices_local=vertices,
        ball_uv=np.array(
            [[[.125, .25], [.25, .375], [.375, .5]],
             [[.75, .5], [0., 0.], [.875, .625]]],
            dtype=np.float32,
        ),
        ball_vis=np.array([[True, True, True], [True, False, True]]),
        ball_3d=np.zeros((frames, 3), np.float32),
        human_kp_2d=np.zeros((1, 2, frames, 17, 2), np.float32),
        human_kp_vis=np.ones((1, 2, frames, 17), np.float32),
        player_track_ids=np.array([0], np.int32),
        player_kp_3d=joints,
        player_observed=np.ones((1, frames), bool),
        player_valid=player_valid,
        player_heading_valid=player_valid.copy(),
        player_kp_3d_vis=joints_vis,
        player_smpl_valid=np.array([[True, False, False]]),
        ball_3d_valid=np.array([True, False, False]),
        player_rejection_code=np.where(player_valid, 0, 4).astype(np.uint8),
        player_kp_3d_rejection_code=np.where(joints_vis, 0, 1).astype(np.uint8),
        ball_rejection_code=np.array(
            [PointRejection.VALID, PointRejection.INSUFFICIENT_VIEWS, PointRejection.DEGENERATE_RAYS],
            np.uint8,
        ),
        metadata={"scene_schema_version": 2, "court_reference": {"camera_ids": ["near", "far"]}},
    )


@pytest.fixture
def v4_scene(v2_scene: SceneResult) -> SceneResult:
    from src.tennis_scene.ball_event_labels import (
        EVENT_CLASSES_V4,
        EVENT_SUBTYPES_V4,
    )
    from src.tennis_scene.ball_event_schema import ball_event_metadata


    provenance = {
        "code_commit": "a" * 40,
        "annotation_sha256": "b" * 64,
        "labeler": "codex",
        "labeler_original": "Codex gpt-6.2-sol (xhigh)",
    }
    return replace(
        v2_scene,
        metadata={
            **v2_scene.metadata,
            "scene_schema_version": 4,
            "ball_events": ball_event_metadata("annotation", provenance, scene_version=4),
        },
        ball_event_frame=np.array([0, 1, 1, 2], np.int32),
        ball_event_kind=np.array(
            [EVENT_CLASSES_V4.index(k) for k in ("shot", "bounce", "net", "unknown")],
            np.uint8,
        ),
        ball_event_coverage=np.array([True, True, False]),
        ball_event_status=np.array([0, 0, 1, 2], np.uint8),
        ball_event_frame_uncertainty=np.array([1, 1, 2, 3], np.uint8),
        ball_event_subtype=np.array(
            [EVENT_SUBTYPES_V4.index(s) for s in ("serve_overhead", "bounce", "service_let", "unknown")],
            np.uint8,
        ),
        ball_event_side=np.array([-1, 0, 0, 0], np.int8),
    )


@pytest.fixture
def four_player_v4(v4_scene: SceneResult) -> SceneResult:
    player_fields = (
        "player_position", "player_yaw", "smpl_body_pose", "smpl_global_orient",
        "smpl_betas", "smpl_vertices_local", "human_kp_2d", "human_kp_vis",
        "player_kp_3d", "player_observed", "player_valid", "player_heading_valid",
        "player_kp_3d_vis", "player_smpl_valid", "player_rejection_code",
        "player_kp_3d_rejection_code",
    )
    scene = replace(
        v4_scene, player_track_ids=np.array([21, 7, 15, 43], dtype=np.int32),
        **{name: np.repeat(getattr(v4_scene, name), 4, axis=0) for name in player_fields},
    )
    scene.player_position[0, 0, 0] = -0.0
    scene.player_position[1, 0] = [3.0, -2.0, 0.5]
    return scene
