from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from src.tennis_scene.generate_dataset.pseudo_annotation import (
    SceneRunner,
)
from src.tennis_scene.schema import SceneResult
from tests.support.tennis_scene.annotations import publish_scene_to_clip_store

CLIP_ID = "match_001/clip_000"


IDENTITY = {"checkpoint": "sha-one"}


def _clip(dataset: Path) -> Path:
    return dataset / "clips/clip_000"


def _publishing_runner(scene: SceneResult, calls: list[int] | None = None) -> SceneRunner:
    """Stand in for the orchestrator: leave the export in the clip store, return the scene."""
    def runner(video_paths: Sequence[Path], camera_ids: Sequence[str], clip_dir: Path) -> SceneResult:
        assert [path.name for path in video_paths] == ["cam0.mp4"] and list(camera_ids) == ["cam0"]
        if calls is not None:
            calls.append(1)
        publish_scene_to_clip_store(clip_dir, CLIP_ID, scene)
        return scene
    return runner
