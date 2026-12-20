import sys
from pathlib import Path

import pytest

from src.tasks.event_vlm.serving.engine import __main__ as cli
from src.tasks.event_vlm.serving.engine.admission import require_admission


def test_cli_has_no_unmanaged_vllm_entrypoint(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["engine", "_vllm"])
    with pytest.raises(SystemExit, match="2"):
        cli._dispatch()
    assert "invalid choice" in capsys.readouterr().err


def test_direct_launch_requires_running_queue_membership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TENNIS_RUN_ID", "test-job")
    monkeypatch.setenv("TENNIS_REPRO_DIR", str(tmp_path / "repro" / "test-job"))
    with pytest.raises(RuntimeError, match="active training queue allocation"):
        require_admission(tmp_path)
