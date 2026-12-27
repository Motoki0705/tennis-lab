"""CPU-only contracts for the 18-shard Qwen cache, without loading a real LM."""

import json
import os
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import pytest

from src.tasks.event_vlm.evaluation.model_files import model_file_digests
from src.tasks.mono_scene_fm.features import qwen3, weight_check
from src.tasks.mono_scene_fm.features.backbones import backbone


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    cfg = backbone("q38")
    repo = tmp_path / "hf" / "models--Qwen--Qwen3.8-27B"
    root: Path = repo / "snapshots" / cfg.spec.revision
    root.mkdir(parents=True)
    # Git blob ID of "{}" (git hash-object), not its SHA-256.
    blob = repo / "blobs" / "9e26dfeeb6e641a33dae4961196235bdb965b21b"
    blob.parent.mkdir()
    blob.write_bytes(b"{}")
    (root / "config.json").symlink_to(f"../../blobs/{blob.name}")
    (root / ".gitattributes").write_bytes(b"hidden")
    names = {str(i): f"part-{i}.safetensors" for i in range(18)}
    for name in names.values():
        (root / name).write_bytes(name.encode())
    (root / "model.safetensors.index.json").write_text(
        json.dumps(dict(weight_map=names))
    )
    return root


def test_verified_snapshot_matches_old_identity(tmp_path: Path, snapshot: Path) -> None:
    cfg, hf, private = backbone("q38"), tmp_path / "hf", tmp_path / "private"
    expected = model_file_digests(snapshot)
    all_digests = model_file_digests(snapshot, include_hidden=True)
    path = weight_check.prepare(cfg, hf, private)
    assert path.is_relative_to(private)
    assert model_file_digests(snapshot, include_hidden=True) == all_digests
    doc = json.loads(path.read_bytes())
    assert doc["revision"] == cfg.spec.revision
    assert datetime.fromisoformat(doc["verified_at"]).tzinfo is not None
    assert len(doc["git_commit"]) == 40
    assert {k: v["sha256"] for k, v in doc["files"].items()} == all_digests
    file = snapshot / "config.json"
    info = doc["files"][file.name]
    assert info["path"] == str(file.resolve())
    assert info["inode"] == file.stat().st_ino
    assert info["mtime_ns"] == file.stat().st_mtime_ns
    assert info["size"] == 2
    with patch.object(
        weight_check, "file_sha256", side_effect=AssertionError("rehash")
    ):
        root, hashes, audit = weight_check.verified_snapshot(cfg, hf, private)
    assert root == snapshot and hashes == expected
    assert audit["record_sha256"] == sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    "change",
    [
        "size",
        "mtime_ns",
        "inode",
        "path",
        "link",
        "missing",
        "extra",
        "revision",
        "checksum",
    ],
)
def test_refuses_changed_snapshot(tmp_path: Path, snapshot: Path, change: str) -> None:
    cfg, hf, private = backbone("q38"), tmp_path / "hf", tmp_path / "private"
    record = weight_check.prepare(cfg, hf, private)
    shard = snapshot / "part-1.safetensors"
    stat = shard.stat()
    match = change
    if change == "size":
        shard.write_bytes(b"short")
    elif change == "mtime_ns":
        os.utime(shard, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1))
    elif change == "inode":
        replacement = tmp_path / "other"
        replacement.write_bytes(shard.read_bytes())
        os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        replacement.replace(shard)
    elif change == "path":
        other = tmp_path / "other"
        shard.rename(other)
        shard.symlink_to(other)
    elif change == "link":
        link = snapshot / "config.json"
        same_target = link.resolve()
        link.unlink()
        link.symlink_to(same_target)
    elif change == "missing":
        (snapshot / ".gitattributes").unlink()
    elif change == "extra":
        (snapshot / "unexpected.txt").touch()
    else:
        doc = json.loads(record.read_bytes())
        if change == "revision":
            doc["revision"] = "0" * 40
        else:
            doc["files"][shard.name]["sha256"] = "0" * 64
            match = "Damaged"
        record.write_text(json.dumps(doc))
    with (
        patch.object(weight_check, "file_sha256", side_effect=AssertionError("rehash")),
        pytest.raises(ValueError, match=match),
    ):
        qwen3.load(cfg, hf, private)


def test_no_record_no_load(tmp_path: Path, snapshot: Path) -> None:
    with pytest.raises(FileNotFoundError, match="prepare_features.sh q38"):
        qwen3.load(backbone("q38"), tmp_path / "hf", tmp_path / "private")


def test_rejects_bad_git_blob_and_unsafe_destination(
    tmp_path: Path, snapshot: Path
) -> None:
    cfg, hf, private = backbone("q38"), tmp_path / "hf", tmp_path / "private"
    with pytest.raises(ValueError, match="outside the HF cache"):
        weight_check.prepare(cfg, hf, hf)
    (snapshot / "config.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="Corrupt HF blob config.json"):
        weight_check.prepare(cfg, hf, private)
    assert not private.exists()


def test_snapshot_changes_during_hash(tmp_path: Path, snapshot: Path) -> None:
    real_hash = weight_check.file_sha256

    def mutate(path: Path) -> str:
        digest: str = real_hash(path)
        if path.name == "part-1.safetensors":
            path.write_bytes(b"changed")
        return digest

    with (
        patch.object(weight_check, "file_sha256", mutate),
        pytest.raises(ValueError, match="part-1.safetensors size"),
    ):
        weight_check.prepare(backbone("q38"), tmp_path / "hf", tmp_path / "private")
    assert not (tmp_path / "private").exists()
