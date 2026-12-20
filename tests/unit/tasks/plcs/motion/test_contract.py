"""Contract, persistence, and rigid-placement tests for PLCS motions."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.tasks.plcs.motion import (
    Coco17MotionClip,
    place_motion_on_court,
)
from src.utils.schema.court_normalization import denormalize_court_position
from tests.support.tasks.plcs.motion.contract_fixtures import _clip


def test_motion_contract_rejects_non_rotation_and_wrong_confidence_dtype() -> None:
    clip = _clip()
    invalid_rotation = clip.root_rotation.copy()
    invalid_rotation[0, 0, 0] = 2.0
    with pytest.raises(ValueError, match="orthonormal"):
        replace(clip, root_rotation=invalid_rotation)
    with pytest.raises(TypeError, match="joint_confidence must use float32"):
        Coco17MotionClip(
            source_id=clip.source_id,
            source_path=clip.source_path,
            source_kind=clip.source_kind,
            category=clip.category,
            gender=clip.gender,
            fps=clip.fps,
            timestamps_s=clip.timestamps_s,
            joints_3d_m=clip.joints_3d_m,
            root_translation_m=clip.root_translation_m,
            root_rotation=clip.root_rotation,
            joint_confidence=clip.joint_confidence.astype(np.float64),
            frame_valid=clip.frame_valid,
            provenance=clip.provenance,
        )


def test_motion_contract_rejects_timestamps_that_disagree_with_fps() -> None:
    clip = _clip()
    timestamps = clip.timestamps_s.copy()
    timestamps[-1] += 0.01

    with pytest.raises(ValueError, match="constant interval 1 / fps"):
        replace(clip, timestamps_s=timestamps)


def test_court_placement_preserves_relative_translation_and_root_heading() -> None:
    clip = _clip()
    placed = place_motion_on_court(
        clip,
        initial_x_m=2.0,
        initial_y_m=-3.0,
        initial_yaw_rad=np.pi / 2,
    )

    world_root = denormalize_court_position(placed.position)
    np.testing.assert_allclose(world_root[0], [2.0, -3.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(world_root[-1], [2.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(
        placed.rotation,
        np.repeat(np.asarray([[0.0, 1.0]], dtype=np.float32), 4, axis=0),
        atol=1e-6,
    )
    np.testing.assert_allclose(placed.canonical_pose_3d[:, 5, 1], 0.5, atol=1e-6)
