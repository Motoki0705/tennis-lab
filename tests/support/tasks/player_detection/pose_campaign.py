from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.tasks.ball_detection.data.datasets.reader import BallDataset
from tests.support.tasks.player_detection.pose_images import web_images
from tests.unit.tasks.ball_detection.data.datasets.test_dataset import (
    meiji_4cam_root as meiji_4cam_root,
)


def raw_tracks() -> dict:
    return {
        "track_ids": np.array([3, 8], np.int64),
        "frame_index": np.arange(4, dtype=np.int32),
        "pts": np.arange(4, dtype=np.int64),
        "detection_rows": np.array([[0, 1, -1, -1], [-1, -1, 2, 3]], np.int64),
        "boxes": np.ones((2, 4, 4), np.float32) * np.array([2, 2, 15, 20], np.float32),
        "keypoints": np.stack(
            [np.ones((4, 17, 3), np.float32), np.ones((4, 17, 3), np.float32) * 2]
        ),
    }


@pytest.fixture
def store(tmp_path: Path) -> BallDataset:
    return web_images(tmp_path / "data/ball_detection/web")
