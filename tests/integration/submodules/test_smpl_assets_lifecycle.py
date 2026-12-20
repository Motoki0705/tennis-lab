from __future__ import annotations

from pathlib import Path

from src.submodules import smpl_assets
from tests.support.smpl_assets import source_tree as source_tree


def test_install_verifies_copies_and_preserves_matching_files(source_tree: Path, tmp_path: Path) -> None:
    checkpoint = tmp_path / "published-models"
    installed = smpl_assets.install_smpl_assets(gvhmr_root=source_tree, checkpoint_root=checkpoint)
    assert len(installed) == 5
    for name, source in smpl_assets.SMPL_ASSET_SOURCES.items():
        assert (checkpoint / source.checkpoint_path).read_bytes() == name.encode()
    mtimes = [path.stat().st_mtime_ns for path in installed]
    assert smpl_assets.install_smpl_assets(gvhmr_root=source_tree, checkpoint_root=checkpoint) == installed
    assert [path.stat().st_mtime_ns for path in installed] == mtimes
