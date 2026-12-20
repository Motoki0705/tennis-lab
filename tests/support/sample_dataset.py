from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import Mock

import pytest

from src.utils import sample_dataset as sample


@pytest.fixture
def content(monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes]:
    files = {
        p.filename: f"sample {p.filename}".encode() for p in sample.PUBLISHED_FILES
    }
    monkeypatch.setattr(
        sample,
        "PUBLISHED_FILES",
        tuple(
            sample.PublishedSampleFile(name, hashlib.sha256(data).hexdigest())
            for name, data in files.items()
        ),
    )
    return files


@pytest.fixture
def download(
    tmp_path: Path, content: dict[str, bytes], monkeypatch: pytest.MonkeyPatch
) -> Mock:
    cache = tmp_path / "hub-cache"
    cache.mkdir()
    for name, data in content.items():
        (cache / name).write_bytes(data)
    mock = Mock(side_effect=lambda **kwargs: str(cache / kwargs["filename"]))
    monkeypatch.setattr(sample, "hf_hub_download", mock)
    return mock
