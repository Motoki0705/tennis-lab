from __future__ import annotations

from pathlib import Path

import pytest

from src.submodules import smpl_assets
from src.submodules.scripts import install_smpl_assets as install_cli
from src.submodules.smpl_assets import SMPL_ASSET_SOURCES
from tests.support.smpl_assets import source_tree as source_tree


def test_list_cli_exposes_all_sources_without_requiring_a_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    checkpoint = tmp_path / "published-models"
    monkeypatch.setattr("sys.argv", [
        "install_smpl_assets", "--list", "--checkpoint-root", str(checkpoint),
    ])
    install_cli.main()
    output = capsys.readouterr().out
    for source in SMPL_ASSET_SOURCES.values():
        assert source.source_url in output
        assert source.sha256 in output
        assert str(checkpoint / source.checkpoint_path) in output
    assert not checkpoint.exists()


def test_install_cli_accepts_explicit_absolute_roots(
    source_tree: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    checkpoint = tmp_path / "published-models"
    monkeypatch.setattr("sys.argv", [
        "install_smpl_assets", "--gvhmr-root", str(source_tree),
        "--checkpoint-root", str(checkpoint),
    ])

    install_cli.main()

    assert set(capsys.readouterr().out.splitlines()) == {
        str(checkpoint / source.checkpoint_path)
        for source in smpl_assets.SMPL_ASSET_SOURCES.values()
    }
    for name, source in smpl_assets.SMPL_ASSET_SOURCES.items():
        assert (checkpoint / source.checkpoint_path).read_bytes() == name.encode()
