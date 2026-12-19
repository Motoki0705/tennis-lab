"""Residents hand over to a new active generation between work items, alone.

The test process is a launch of generation ``GEN`` with a temporary
``TL_RUNTIME_HOME``; each test moves ``active`` the way ``tl-runtime update``
does. systemd's ``Restart=always`` then starts the new generation, which the
unit tests in ``test_ops_control.py`` check for the installed units.
"""

from __future__ import annotations

import fcntl
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

GEN, NEW = "000001-aaaaaaaaaaaa", "000002-bbbbbbbbbbbb"


@pytest.fixture
def generation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "tl-runtime"
    home.mkdir()
    (home / "active").symlink_to(f"generations/{GEN}")
    monkeypatch.setenv("TL_RUNTIME_HOME", str(home))
    monkeypatch.setenv("TL_RUNTIME_GENERATION", GEN)
    monkeypatch.setenv("TL_RUNTIME_SOURCE_SHA", "a" * 40)
    monkeypatch.delenv("TL_RUNTIME_GENERATION_FD", raising=False)
    return home


def activate(home: Path, generation: str) -> None:
    """Switch ``active`` atomically, as the update service does."""
    staged = home / "active.next"
    staged.symlink_to(f"generations/{generation}")
    os.replace(staged, home / "active")


def handovers(err: str) -> list[dict[str, Any]]:
    events = [json.loads(line) for line in err.splitlines() if line.startswith("{")]
    return [event for event in events if event.get("event") == "runtime_handover"]


def test_capacity_watchdog_finishes_the_sample_then_hands_over(
    generation: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    watchdog = importlib.import_module("d_capacity.watchdog")
    samples: list[Path] = []

    def observe(path: Path) -> bool:
        samples.append(path)
        if len(samples) == 2:
            activate(generation, NEW)  # Lands while the second sample runs.
        return True

    monkeypatch.setattr(watchdog, "observe", observe)
    monkeypatch.setattr(watchdog, "INTERVAL_SECONDS", 0)
    state = tmp_path / "capacity.json"
    monkeypatch.setattr(sys, "argv", ["watchdog", "--state-file", str(state)])
    assert watchdog.main() == 0
    # The running sample completed and no further sample started.
    assert samples == [state, state]
    assert handovers(capsys.readouterr().err) == [
        {"event": "runtime_handover", "entry": "d-capacity-watchdog", "generation": GEN}
    ]


def test_capacity_watchdog_refuses_a_second_owner(
    generation: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    watchdog = importlib.import_module("d_capacity.watchdog")
    state = tmp_path / "capacity.json"
    monkeypatch.setattr(watchdog, "observe", pytest.fail)
    monkeypatch.setattr(sys, "argv", ["watchdog", "--state-file", str(state)])
    with state.with_suffix(".lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert watchdog.main() == 1
    assert "watchdog state unavailable" in capsys.readouterr().err


def test_development_launch_never_hands_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resident = importlib.import_module("runtime.resident")
    home = tmp_path / "tl-runtime"
    home.mkdir()
    (home / "active").symlink_to(f"generations/{NEW}")
    monkeypatch.setenv("TL_RUNTIME_HOME", str(home))
    assert not resident.handover_due("d-capacity-watchdog")
