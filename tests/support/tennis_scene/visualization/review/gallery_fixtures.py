from __future__ import annotations

from pathlib import Path

import pytest

from src.tennis_scene.pipeline.contracts import (
    ClipSource,
    SourceVideo,
)
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.utils.io import json_value


@pytest.fixture
def gallery_store(tmp_path: Path) -> ClipStore:
    videos = tuple(
        SourceVideo(camera, tmp_path / f"{camera}.mp4", "a" * 64, 3, 30., 640, 360)
        for camera in ("cam0", "cam1", "cam2")
    )
    return ClipStore(tmp_path / "store", json_value(ClipSource("clip", videos)))
