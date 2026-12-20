from __future__ import annotations

import sys
from importlib import import_module
from types import ModuleType

import pytest

from tests.support.tennis_scene.topdown_comparison import RUN
from tests.support.tennis_scene.topdown_comparison import compare_speed as compare_speed


@pytest.fixture
def run_modules(monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, ...]:
    monkeypatch.syspath_prepend(str(RUN))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    return tuple(
        import_module(name) for name in ("evaluate", "fixed_inputs", "pose_contract")
    )
