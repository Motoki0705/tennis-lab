"""The prepared clip ledger must unambiguously bind a clip to its source."""

from pathlib import Path

import pytest

from src.tasks.annotation.prepared.contracts import ClipManifest
from src.tasks.annotation.prepared.layout import (
    done_video_path,
    published_video_path,
    video_path,
)
from src.tasks.annotation.prepared.manifests import load_prepared_manifests
from src.utils.io import write_json_atomic


def test_receipt_cannot_name_another_manifest(
    tmp_path: Path, manifest: ClipManifest
) -> None:
    run = tmp_path / "_preparation" / manifest.source.source_id / "run"
    path = run / "clips" / manifest.clip_id / "clip_manifest.json"
    write_json_atomic(path, manifest.model_dump())
    write_json_atomic(
        run / "ready" / f"{manifest.clip_id}.json",
        {"files": {path.name: "0" * 64, manifest.filename: manifest.sha256}},
    )
    with pytest.raises(ValueError, match="preparation receipt mismatch"):
        load_prepared_manifests(tmp_path)


def test_published_video_rejects_ambiguous_and_linked_inputs(
    tmp_path: Path, manifest: ClipManifest
) -> None:
    pending = video_path(tmp_path, manifest)
    done = done_video_path(tmp_path, manifest)
    for path in (pending, done):
        path.parent.mkdir(parents=True)
        path.touch()
    with pytest.raises(ValueError, match="both videos and done"):
        published_video_path(tmp_path, manifest)
    pending.unlink()
    assert published_video_path(tmp_path, manifest) == done
    pending.symlink_to(done)
    with pytest.raises(ValueError, match="symlinks"):
        published_video_path(tmp_path, manifest)
