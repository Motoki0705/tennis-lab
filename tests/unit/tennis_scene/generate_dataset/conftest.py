"""Fixtures for structured real-dataset generation tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.schema import SceneResult
from tests.support.tennis_scene.video_dataset import add_clip


@pytest.fixture
def structured_dataset(tmp_path: Path) -> Path:
    """Create one indexed clip without requiring an actual video codec."""
    root = tmp_path / "match_001"
    add_clip(root, "match_001/clip_000", frames=3, cameras=1, width=64, height=36)
    return root


@pytest.fixture
def valid_scene_result() -> SceneResult:
    """Return a complete declared-pipeline v2 scene for the one-camera clip."""
    n, t, p, k = 1, 3, 2, 14
    valid: NDArray[np.bool_] = np.ones((p, t), bool)
    return SceneResult(
        num_frames=t,
        fps=30.0,
        width=64,
        height=36,
        court_kp=np.zeros((n, t, k, 2), dtype=np.float32),
        court_vis=np.ones((n, t, k), dtype=np.float32),
        player_position=np.zeros((p, t, 3), dtype=np.float32),
        player_yaw=np.zeros((p, t), dtype=np.float32),
        ball_uv=np.zeros((n, t, 2), dtype=np.float32),
        ball_vis=np.ones((n, t), dtype=np.bool_),
        ball_3d=np.zeros((t, 3), dtype=np.float32),
        human_kp_2d=np.zeros((p, n, t, 17, 2), dtype=np.float32),
        human_kp_vis=np.ones((p, n, t, 17), dtype=np.float32),
        player_track_ids=np.arange(p, dtype=np.int32),
        player_kp_3d=np.zeros((p, t, 17, 3), dtype=np.float32),
        player_observed=valid.copy(),
        player_valid=valid.copy(),
        player_heading_valid=valid.copy(),
        player_kp_3d_vis=np.ones((p, t, 17), bool),
        player_smpl_valid=np.zeros((p, t), bool),
        ball_3d_valid=np.zeros(t, bool),  # one camera cannot triangulate
        player_rejection_code=np.zeros((p, t), np.uint8),
        player_kp_3d_rejection_code=np.zeros((p, t, 17), np.uint8),
        ball_rejection_code=np.ones(t, np.uint8),
        metadata={"scene_schema_version": 2, "pipeline_contract": "declared_components_v1", "status": "ok",
                  "validity_statistics": {}, "dataset_clip_id": "match_001/clip_000",
                  "court_reference": {"camera_ids": ["cam0"]}},
    )
