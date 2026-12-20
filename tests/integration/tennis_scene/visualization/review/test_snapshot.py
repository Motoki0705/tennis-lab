from dataclasses import fields

from src.tennis_scene.schema import SceneResult
from src.tennis_scene.visualization.review.snapshot import (
    scene_snapshot,
)
from tests.unit.tennis_scene.conftest import v2_scene as v2_scene


def test_snapshot_keeps_3d_masks_and_does_not_publish_meshes(v2_scene: SceneResult) -> None:
    scene = v2_scene
    scene.metadata.update(camera_ids=["cam0", "cam1"], status="partial")
    value = {item.name: getattr(scene, item.name) for item in fields(scene)}
    snapshot = scene_snapshot(value)
    assert snapshot["arrays"]["ball_3d_valid"] == scene.ball_3d_valid.tolist()
    assert snapshot["arrays"]["player_valid"] == scene.player_valid.tolist()
    assert "smpl_vertices_local" not in snapshot["arrays"]
    assert all(gap["end"] > gap["start"] for gap in snapshot["gaps"])
