from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest

from src.submodules import people_model_assets as assets
from tests.support.people_model_assets import checkpoint as checkpoint


@pytest.mark.parametrize("content", [b"official bytes", b"another model"])
def test_install_verifies_a_concurrent_destination(
    checkpoint: assets.PeopleModelCheckpoint, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, content: bytes,
) -> None:
    def download(url: str, *, timeout: int) -> BytesIO:
        return BytesIO(b"official bytes")

    def racing_link(source: Path, destination: Path) -> None:
        destination.write_bytes(content)
        raise FileExistsError(destination)

    path = tmp_path / "model.pth"
    monkeypatch.setattr(assets, "urlopen", download)
    monkeypatch.setattr(assets.os, "link", racing_link)
    if content == b"official bytes":
        assets.install_checkpoint(checkpoint, path)
    else:
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            assets.install_checkpoint(checkpoint, path)
    assert path.read_bytes() == content
    assert list(tmp_path.iterdir()) == [path]
