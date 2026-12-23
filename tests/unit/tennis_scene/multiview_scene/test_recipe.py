"""Contracts at the saved tracking, scene assembly and publication boundaries."""

from argparse import Namespace
from typing import Any

import numpy as np
import pytest

from src.tasks.person_tracking.features import FeatureConfig
from src.tennis_scene.multiview_scene.__main__ import run_recipe
from src.tennis_scene.multiview_scene.inputs import assemble_players
from src.tennis_scene.multiview_scene.report import completion
from tests.support.tennis_scene.multiview_scene.scene_inputs import (
    two_players_with_a_gap,
)


def test_crops_use_the_original_detector_row_per_camera_and_preserve_gap_masks() -> (
    None
):
    source, tracks, candidates, detections, poses = two_players_with_a_gap()
    result = assemble_players(
        source,
        tracks,
        candidates,
        detections,
        poses,
        players_per_side=1,
        threshold=0.25,
        crops=FeatureConfig(),
    )
    assert result.sides == (-1, 1)
    np.testing.assert_array_equal(result.source_rows[0, :, 2], [4, -1, 4])
    np.testing.assert_array_equal(result.grouped.uv_px[0, 2, 2, 5], [49, 60])
    np.testing.assert_allclose(result.raw.boxes_xys[2, 2, 0], [28, 35, 36])
    np.testing.assert_array_equal(result.source_rows[0, :, 1], [-1, -1, -1])
    assert result.interpolated_joints[0, 1, 5] and not result.skeleton.valid[0, 1].any()
    assert not result.raw.observed[:, 1, 0].any()
    with pytest.raises(ValueError, match="Required 2 selected IDs per side"):
        assemble_players(
            source,
            tracks,
            candidates,
            detections,
            poses,
            players_per_side=2,
            threshold=0.25,
            crops=FeatureConfig(),
        )
    # Grouping zero-fills this left shoulder, although the 3D pose used it.
    poses[0].keypoints[0, 5, 2] = 0.2
    with pytest.raises(ValueError, match="1 joint observation.*visibility threshold"):
        assemble_players(
            source,
            tracks,
            candidates,
            detections,
            poses,
            players_per_side=1,
            threshold=0.25,
            crops=FeatureConfig(),
        )


def test_completion_distinguishes_body_availability_from_scene_and_ball() -> None:
    missing = completion("test/clip0", 5, (3, 8), {3: -1, 8: 1}, 1, None, {})
    assert missing["selected_negative"] == missing["selected_positive"] == 1
    assert "scene_missing" in missing["reason"] and not missing["complete"]
    fields: dict[str, Any] = {
        "player_track_ids": np.array([3, 8]),
        "player_valid": np.ones((2, 5), dtype=bool),
        "player_smpl_valid": np.array([[1, 0, 0, 0, 1], [0, 0, 0, 0, 1]], dtype=bool),
        "player_kp_3d_vis": np.zeros((2, 5, 17), dtype=bool),
        "ball_3d_valid": np.array([1, 1, 0, 0, 0], dtype=bool),
    }
    scene = completion("test/clip0", 5, (3, 8), {3: -1, 8: 1}, 1, None, fields)
    assert scene["all_placed_frames"] == 1
    assert scene["all_gvhmr_frames"] == 0
    assert scene["ball_3d_frames"] == 2 and scene["ball_3d_ratio"] == 0.4
    assert scene["reason"] == "gvhmr_missing_for_selected_id" and not scene["complete"]


@pytest.mark.parametrize("recipe", ["ecpose", "fasthmr"])
def test_gvhmr_does_not_accept_progress_from_another_recipe(recipe: str) -> None:
    with pytest.raises(ValueError, match="requires progress from recipe=standard"):
        run_recipe(Namespace(), (), {"pipeline_config_yaml": f"recipe: {recipe}"}, prepare_only=True)
