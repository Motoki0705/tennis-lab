from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest

from tests.support.agents_ops.d_capacity_inputs import (
    GIB,
)
from tests.support.agents_ops.d_capacity_inputs import capacity as capacity
from tests.unit.agents_ops.conftest import runtime_dev_home as runtime_dev_home
from tests.unit.agents_ops.conftest import runtime_dev_launch as runtime_dev_launch


def test_watchdog_notifies_recovery_after_runtime_state_is_lost(
    capacity: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    watchdog = importlib.import_module("d_capacity.watchdog")
    path = tmp_path / "status.json"
    available = 19 * GIB
    monkeypatch.setattr(capacity, "measure_available_bytes", lambda: available)
    titles: list[str] = []

    def notify(title: str, body: str) -> None:
        titles.append(title)

    assert watchdog.observe(path, notify)
    path.unlink()
    available = 20 * GIB
    assert watchdog.observe(path, notify)
    assert watchdog.observe(path, notify)
    assert titles == ["tennis-lab D: capacity low", "tennis-lab D: capacity recovered"]
