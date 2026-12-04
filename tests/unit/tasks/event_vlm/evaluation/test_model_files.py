import hashlib
from pathlib import Path

import pytest

from src.tasks.event_vlm.evaluation import model_files
from src.tasks.event_vlm.vlm_inputs import MODEL_SPECS


def test_pinned_hub_identity_tracks_shard_links_and_model_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = MODEL_SPECS["M4"]
    repository = tmp_path / ("models--" + spec.repo_id.replace("/", "--"))
    snapshot = repository / "snapshots" / spec.revision
    snapshot.mkdir(parents=True)
    blobs = repository / "blobs"
    blobs.mkdir()
    config = snapshot / "config.json"
    config.write_text('{"param": 1}', encoding="utf-8")
    shard = snapshot / "model-00001-of-00001.safetensors"
    first = blobs / hashlib.sha256(b"first").hexdigest()
    first.write_bytes(b"first")
    shard.symlink_to(first)

    def hash_regular_file(path: Path) -> str:
        assert path.parent != blobs, "Pinned LFS weights should not be read"
        return hashlib.sha256(path.read_bytes()).hexdigest()

    monkeypatch.setattr(model_files, "sha256_file", hash_regular_file)
    original = model_files.model_files_sha256(tmp_path, "M4", None)
    config.write_text('{"param": 2}', encoding="utf-8")
    assert model_files.model_files_sha256(tmp_path, "M4", None) != original
    config.write_text('{"param": 1}', encoding="utf-8")

    second = blobs / hashlib.sha256(b"second").hexdigest()
    second.write_bytes(b"second")
    shard.unlink()
    shard.symlink_to(second)
    assert model_files.model_files_sha256(tmp_path, "M4", None) != original
