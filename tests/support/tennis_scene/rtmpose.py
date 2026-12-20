from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest

RUN = (
    Path(__file__).resolve().parents[3]
    / "knowledge/runs/run-meiji-topdown-pose-comparison"
)


@pytest.fixture
def rtmpose(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(RUN))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    return import_module("rtmpose")


@pytest.fixture
def rtmpose_speed(rtmpose: ModuleType, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(RUN.parent / "run-person-model-speed-baseline"))
    return import_module("rtmpose_speed")
