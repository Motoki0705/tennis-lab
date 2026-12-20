from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from src.submodules import smpl_assets
from src.submodules.smpl_assets import SMPL_ASSET_SOURCES, SmplAssetSource


@pytest.fixture
def source_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Five synthetic files with real hashes; no licensed binaries in tests."""
    upstream = tmp_path / "official-checkout"
    sources = {}
    for name, source in SMPL_ASSET_SOURCES.items():
        data = name.encode()
        path = upstream / source.upstream_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        sources[name] = SmplAssetSource(source.upstream_path, hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(smpl_assets, "SMPL_ASSET_SOURCES", sources)
    return upstream
