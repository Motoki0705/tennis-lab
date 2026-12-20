from pathlib import Path

import pytest

from src.tennis_scene.match_layout import MatchLayout
from tests.support.tennis_scene.video_dataset import write_clip_metadata


@pytest.fixture
def layout(tmp_path: Path) -> MatchLayout:
    layout = MatchLayout(tmp_path / "match_007")
    for name in ("clip_003", "clip_015"):
        write_clip_metadata(layout.root, layout.clip_id(name))
    return layout
