from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import Mock

import pytest

from src.utils import model_weights as weights


@pytest.fixture
def published_content(monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes]:
    content = {"court": b"court checkpoint", "ball": b"ball checkpoint"}
    registry = tuple(
        weights.PublishedWeight(
            name, f"{name}_detection/release.ckpt", hashlib.sha256(data).hexdigest()
        )
        for name, data in content.items()
    )
    monkeypatch.setattr(weights, "PUBLISHED_WEIGHTS", registry)
    return content


@pytest.fixture
def published(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    published_content: dict[str, bytes],
) -> tuple[dict[str, bytes], Mock]:
    content = published_content
    registry = weights.PUBLISHED_WEIGHTS
    cache = tmp_path / "hub-cache"
    cache.mkdir()
    for weight in registry:
        (cache / weight.name).write_bytes(content[weight.name])
    download = Mock(
        side_effect=lambda **kwargs: str(
            cache
            / next(
                weight.name
                for weight in registry
                if weight.filename == kwargs["filename"]
            )
        )
    )
    monkeypatch.setattr(weights, "hf_hub_download", download)
    return content, download
