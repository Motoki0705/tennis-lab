from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

from src.utils import model_weights as weights
from tests.support.model_weights import published as published
from tests.support.model_weights import published_content as published_content


def test_download_places_verified_assets_under_pipeline_paths(
    tmp_path: Path,
    published: tuple[dict[str, bytes], Mock],
) -> None:
    content, download = published
    root = tmp_path / "ckpt"
    paths = weights.ensure_weights(root, revision="fixed-release")
    assert len(paths) == 2
    for weight, path in zip(weights.PUBLISHED_WEIGHTS, paths, strict=True):
        assert path == root / weight.filename
        assert path.read_bytes() == content[weight.name]
        download.assert_any_call(
            repo_id="Motoki098/tennis-lab-models",
            filename=weight.filename,
            repo_type="model",
            revision="fixed-release",
            force_download=True,
        )
    assert download.call_count == 2
    assert not list(root.rglob("*.tmp"))
