from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.tasks.ball_detection.visualization.review.players import PlayerCatalog
from src.tasks.player_detection.annotation.pose.observations import raw_directory
from tests.support.tasks.player_detection.pose_images import web_images
from tests.support.tasks.player_detection.pose_review import write_review_poses


@pytest.fixture
def assets(tmp_path: Path) -> dict[str, Any]:
    data = tmp_path / "data"
    poses = write_review_poses(data)
    snapshot = data / "ball_detection/web"
    keys = ("new", "approved", "held", "waiting", "unbuilt", "skipped", "boxes")
    public = web_images(tmp_path / "appended", keys, count=6)
    catalog = PlayerCatalog(data, tmp_path)
    return dict(
        catalog=catalog,
        public=public,
        snapshot=snapshot,
        poses=poses,
        raw=raw_directory(poses, "chat_annotation/video__approved"),
        identity="players/poses-web",
        root=tmp_path,
    )
