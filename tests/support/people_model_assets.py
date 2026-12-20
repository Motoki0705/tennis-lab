from __future__ import annotations

import hashlib

import pytest

from src.submodules import people_model_assets as assets


@pytest.fixture
def checkpoint(monkeypatch: pytest.MonkeyPatch) -> assets.PeopleModelCheckpoint:
    checkpoint = assets.PeopleModelCheckpoint(
        "example/model.pth",
        "https://example.test/model.pth",
        hashlib.sha256(b"official bytes").hexdigest(),
    )
    monkeypatch.setitem(assets.PEOPLE_MODEL_CHECKPOINTS, "rfdetr-l", checkpoint)
    return checkpoint
