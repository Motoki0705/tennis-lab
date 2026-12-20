"""Keep loader fixtures independent of the checkout's current commit."""

import pytest


@pytest.fixture(autouse=True)
def fixed_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.tasks.ball_detection.data.datamodule.git_commit", lambda: "a" * 40)
