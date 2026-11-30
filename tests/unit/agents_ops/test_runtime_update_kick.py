"""The merge-confirmation kick queues the update unit and never raises."""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path

import pytest

OPS = Path(__file__).resolve().parents[3] / ".agents/ops"
FAKE_SYSTEMCTL = """#!/bin/sh
printf '%s\\n' "$*" >> "$KICK_CALLS"
if [ -n "${KICK_FAIL:-}" ]; then
    echo "Unit tennis-lab-runtime-update.service not found." >&2
    exit 5
fi
"""


@pytest.fixture
def systemctl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.syspath_prepend(str(OPS))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "systemctl"
    fake.write_text(FAKE_SYSTEMCTL)
    fake.chmod(0o755)
    calls = tmp_path / "calls.txt"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("KICK_CALLS", str(calls))
    return calls


@pytest.fixture
def generation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TL_RUNTIME_HOME", str(tmp_path / "tl-runtime"))
    monkeypatch.setenv("TL_RUNTIME_GENERATION", "000001-aaaaaaaaaaaa")
    monkeypatch.setenv("TL_RUNTIME_SOURCE_SHA", "a" * 40)


def test_generation_queues_the_update_without_waiting(
    systemctl: Path, generation: None
) -> None:
    kick = importlib.import_module("runtime.update_kick").kick
    assert kick() == {"status": "requested", "unit": "tennis-lab-runtime-update.service"}
    assert systemctl.read_text().splitlines() == [
        "--user start --no-block tennis-lab-runtime-update.service"
    ]


def test_failed_request_is_reported_not_raised(
    systemctl: Path, generation: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KICK_FAIL", "1")
    result = importlib.import_module("runtime.update_kick").kick()
    assert result["status"] == "failed"
    assert result["detail"].startswith("exit 5: Unit tennis-lab-runtime-update")
    json.dumps(result)  # Recorded verbatim in the merge state.


def test_missing_systemctl_is_reported_not_raised(
    systemctl: Path, generation: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    result = importlib.import_module("runtime.update_kick").kick()
    assert result["status"] == "failed" and "systemctl" in result["detail"]


def test_development_launch_does_not_touch_the_host_units(systemctl: Path) -> None:
    result = importlib.import_module("runtime.update_kick").kick()
    assert result == {"status": "skipped", "reason": "dev_launch"}
    assert not systemctl.exists()
