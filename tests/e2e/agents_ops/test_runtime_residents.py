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
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.agents_ops.test_board import board as board
from tests.e2e.agents_ops.test_board_messages import World
from tests.e2e.agents_ops.test_board_messages import world as world
from tests.e2e.agents_ops.test_herdr_labels import labels as labels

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


def test_board_web_has_one_owner_and_drains_on_handover(
    generation: Path,
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    web = importlib.import_module("board.web")
    errors = importlib.import_module("board.errors")
    resident = importlib.import_module("runtime.resident")
    monkeypatch.setattr(web, "HANDOVER_POLL_SECONDS", 0.05)
    env = world.env()
    lock = web.state_root(env) / "board/web.lock"
    exits: list[int] = []
    acquired = threading.Event()

    @contextmanager
    def signal_ownership(path: Path) -> Iterator[bool]:
        with resident.single_owner(path) as owner:
            if owner:
                acquired.set()
            yield owner

    monkeypatch.setattr(web, "single_owner", signal_ownership)
    # A daemon, so a server that never drains fails the join below, not the worker.
    serving = threading.Thread(
        target=lambda: exits.append(web.serve(env, port=0)), daemon=True
    )
    serving.start()
    try:
        assert acquired.wait(timeout=10), "the web resident did not acquire its lock"
        # A second resident, e.g. a restarted unit racing the old one, refuses.
        with pytest.raises(errors.BoardError, match="another board web resident"):
            web.serve(env, port=0)
        assert serving.is_alive()
    finally:
        activate(generation, NEW)
        serving.join(timeout=20)
    assert not serving.is_alive() and exits == [0]
    assert handovers(capsys.readouterr().err) == [
        {"event": "runtime_handover", "entry": "board", "generation": GEN}
    ]
    # The lock died with the owner, so the restarted unit can serve.
    with resident.single_owner(lock) as free:
        assert free


def test_development_launch_never_hands_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resident = importlib.import_module("runtime.resident")
    home = tmp_path / "tl-runtime"
    home.mkdir()
    (home / "active").symlink_to(f"generations/{NEW}")
    monkeypatch.setenv("TL_RUNTIME_HOME", str(home))
    assert not resident.handover_due("board")
