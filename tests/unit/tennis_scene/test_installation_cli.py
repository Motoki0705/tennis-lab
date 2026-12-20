"""Profile state is recorded for resumption only after the backend is verified."""

from pathlib import Path

import pytest

from src.tennis_scene.scripts import setup_installation


def test_setup_cli_rejects_a_log_directory_outside_the_bootstrap_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "checkout"
    logs_root = repo / "outputs/spin-setup"
    logs_root.mkdir(parents=True)
    outside = tmp_path / "external"
    outside.mkdir()
    log_dir = logs_root / "run.external"
    log_dir.symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(setup_installation, "PROJECT_ROOT", repo)
    monkeypatch.setattr(
        setup_installation,
        "run_setup",
        lambda *a, **kw: pytest.fail("unsafe log directory reached setup"),
    )

    assert setup_installation.main(["dev-cpu", str(log_dir), "--no-hooks"]) == 1
    assert "outside" in capsys.readouterr().err
    assert list(outside.iterdir()) == []
