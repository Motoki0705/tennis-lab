"""The Drive skill on top of a Google Drive account in memory."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from tests.support.google_drive import FakeDrive

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / ".agents/skills/tennis-drive/scripts"
TREE_SOURCE = "outputs/court_detection/evaluate/scene-pair-5500-s384-colab/P12-s42"


@pytest.fixture
def drive(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Import the CLI module; its siblings become importable by name as well."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return importlib.import_module("drive")


@pytest.fixture
def backend(drive: ModuleType, account: FakeDrive, tmp_path: Path) -> Any:
    return drive.DriveBackend(
        remote_root="gdrive:tennis_lab", config_path=account.login(tmp_path)
    )


@pytest.fixture
def cli(
    drive: ModuleType, backend: Any, capsys: pytest.CaptureFixture[str]
) -> Callable[..., tuple[int, str]]:
    """Run the CLI in-process and return its exit code and stdout."""

    def call(*arguments: str) -> tuple[int, str]:
        capsys.readouterr()
        code = drive.main(["--rclone-config", str(backend.config_path), *arguments])
        return code, capsys.readouterr().out

    return call
