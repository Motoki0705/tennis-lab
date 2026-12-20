from __future__ import annotations

from pathlib import Path

import pytest

from tests.support.tasks.player_detection.review_worker import ReviewSession


@pytest.fixture
def session(tmp_path: Path) -> ReviewSession:
    return ReviewSession(tmp_path / "annotation")
