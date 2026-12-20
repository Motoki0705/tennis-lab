from __future__ import annotations

from pathlib import Path

import pytest

from tests.support.tasks.player_detection.annotation import Environment


@pytest.fixture
def env(tmp_path: Path) -> Environment:
    return Environment(tmp_path / "annotation")
