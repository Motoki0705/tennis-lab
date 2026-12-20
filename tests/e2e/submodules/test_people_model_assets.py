from __future__ import annotations

import sys
from io import BytesIO
from pathlib import Path

import pytest

from src.submodules import people_model_assets as assets
from src.submodules.scripts.install_people_model_checkpoint import main
from tests.support.people_model_assets import checkpoint as checkpoint


def _run_cli(monkeypatch: pytest.MonkeyPatch, root: Path, *flags: str) -> None:
    monkeypatch.setattr(
        sys, "argv", ["install_people_model_checkpoint", "--model", "rfdetr-l",
                      "--checkpoint-root", str(root), *flags],
    )
    main()


def test_cli_reports_the_source_and_only_downloads_missing_files(
    checkpoint: assets.PeopleModelCheckpoint, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    requests: list[str] = []

    def download(url: str, *, timeout: int) -> BytesIO:
        requests.append(url)
        return BytesIO(b"official bytes")

    monkeypatch.setattr(assets, "urlopen", download)
    root = tmp_path / "checkpoints"
    path = root / "example/model.pth"
    _run_cli(monkeypatch, root, "--list")
    listing = capsys.readouterr().out
    assert checkpoint.source_url in listing
    assert str(path) in listing
    assert checkpoint.sha256 in listing
    assert not root.exists()
    with pytest.raises(FileNotFoundError, match="Required checkpoint file is missing"):
        _run_cli(monkeypatch, root, "--verify-only")
    assert requests == []
    _run_cli(monkeypatch, root)
    _run_cli(monkeypatch, root, "--verify-only")
    _run_cli(monkeypatch, root)
    assert requests == [checkpoint.source_url]
    assert path.read_bytes() == b"official bytes"
