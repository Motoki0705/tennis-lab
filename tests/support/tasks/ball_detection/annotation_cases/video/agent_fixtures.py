from __future__ import annotations

from pathlib import Path

import pytest

from tests.support.tasks.blank_agent import BlankSession


@pytest.fixture
def session(tmp_path: Path) -> BlankSession:
    return BlankSession(tmp_path / "annotation")
