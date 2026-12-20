from pathlib import Path

import pytest

from tests.support.tennis_scene.video_dataset import add_clip


@pytest.fixture
def structured_dataset(tmp_path: Path) -> Path:
    """Create one indexed clip without requiring an actual video codec."""
    root = tmp_path / "match_001"
    add_clip(root, "match_001/clip_000", frames=3, cameras=1, width=64, height=36)
    return root
