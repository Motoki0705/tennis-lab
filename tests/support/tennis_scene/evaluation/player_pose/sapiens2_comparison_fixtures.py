from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def adapter(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).resolve().parents[5]
    monkeypatch.syspath_prepend(
        str(root / "knowledge/runs/run-meiji-topdown-pose-comparison")
    )
    return importlib.import_module("sapiens2")
