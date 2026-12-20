"""Stored masks/lineage, rather than nonzero coordinates, authorize display."""

from dataclasses import fields

import numpy as np
import pytest

from src.tennis_scene.schema import SceneResult
from src.tennis_scene.visualization.review.snapshot import (
    scene_snapshot,
)


def test_snapshot_rejects_a_reason_that_disagrees_with_validity(v2_scene: SceneResult) -> None:
    scene = v2_scene
    scene.metadata.update(camera_ids=["cam0", "cam1"], status="partial")
    value = {item.name: getattr(scene, item.name) for item in fields(scene)}
    value["ball_rejection_code"] = np.zeros_like(scene.ball_rejection_code)
    with pytest.raises(ValueError, match="zero reason must mean valid"):
        scene_snapshot(value)
