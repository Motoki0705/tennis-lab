"""A verified snapshot is a coherent generation, not a successful copy command."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest

from src.utils.artifact_store import ArtifactStoreError
from tests.support.artifact_snapshots import FilesystemStore
from tests.support.artifact_snapshots import store as store


def test_restore_verifies_and_atomically_exposes_original_bytes(store: FilesystemStore) -> None:
    expected = {p.name: p.read_bytes() for p in store.local_root.iterdir()}
    receipt = store.publish("update-1")
    assert receipt["status"] == "verified" and receipt["files"] == 3 and receipt["marker_id"]
    original_root = store.local_root
    store.local_root = original_root.with_name("restored")
    assert store.restore("update-1", manifest_sha256=receipt["manifest_sha256"])["status"] == "verified"
    assert {p.name: p.read_bytes() for p in store.local_root.iterdir()} == expected
    assert not any(command[0] in {"deletefile", "sync", "moveto"} for command in store.commands)


@pytest.mark.parametrize("failure", ["communication", "corrupt", "hash_unavailable", "duplicate", "marker", "local_mutation"])
def test_failed_publication_has_no_verified_receipt_or_completion_marker(store: FilesystemStore, failure: str) -> None:
    store.failure = failure
    with pytest.raises(ArtifactStoreError):
        store.publish("failed")
    assert not (store.storage / "runs/proof/failed/_SNAPSHOT.json").exists()
    assert (store.local_root / "checkpoint.pt").read_bytes() == b"complete checkpoint"


def test_existing_or_partial_generation_cannot_be_overwritten(store: FilesystemStore) -> None:
    store.publish("kept")
    with pytest.raises(ArtifactStoreError, match="already exists"):
        store.publish("kept")
    partial = store.storage / "runs/proof/partial"
    partial.mkdir()
    with pytest.raises(ArtifactStoreError, match="already exists"):
        store.publish("partial")


@pytest.mark.parametrize("damage", ["marker", "payload", "extra", "missing", "local_download"])
def test_restore_rejects_unverified_or_damaged_generations(store: FilesystemStore, damage: str) -> None:
    receipt = store.publish("original")
    remote = store.storage / "runs/proof/original"
    if damage == "marker":
        (remote / "_SNAPSHOT.json").write_text("{}")
    elif damage == "payload":
        (remote / "checkpoint.pt").write_bytes(b"corrupt checkpoint!")
    elif damage == "extra":
        (remote / "extra").write_text("extra")
    elif damage == "missing":
        (remote / "latest.json").unlink()
    else:
        store.failure = "corrupt"
    store.local_root = store.local_root.with_name("restored")
    with pytest.raises(ArtifactStoreError):
        store.restore("original", manifest_sha256=receipt["manifest_sha256"])
    assert not store.local_root.exists()


def test_restore_never_overwrites_an_existing_local_run(store: FilesystemStore) -> None:
    receipt = store.publish("original")
    with pytest.raises(ArtifactStoreError, match="new local"):
        store.restore("original", manifest_sha256=receipt["manifest_sha256"])


@pytest.mark.parametrize("name", ["../escape", "/absolute", "a/b", ".", ".."])
def test_generation_cannot_escape_its_remote_root(store: FilesystemStore, name: str) -> None:
    with pytest.raises(ArtifactStoreError):
        store.publish(name)


def test_restoration_rejects_traversal_even_with_a_matching_marker_hash(store: FilesystemStore) -> None:
    store.publish("unsafe")
    marker = store.storage / "runs/proof/unsafe/_SNAPSHOT.json"
    raw: dict[str, Any] = json.loads(marker.read_text())
    raw["files"]["../escape"] = raw["files"].pop("latest.json")
    marker.write_text(json.dumps(raw))
    store.local_root = store.local_root.with_name("restore")
    with pytest.raises(ArtifactStoreError, match="relative paths"):
        store.restore("unsafe", manifest_sha256=hashlib.sha256(marker.read_bytes()).hexdigest())


def test_snapshot_refuses_local_symlinks(store: FilesystemStore) -> None:
    (store.local_root / "alias").symlink_to(store.local_root / "latest.json")
    with pytest.raises(ArtifactStoreError, match="symlink"):
        store.publish("unsafe")


def test_explicit_file_selection_keeps_previous_generations_without_recopying_them(store: FilesystemStore) -> None:
    previous = store.publish("previous")
    (store.local_root / "checkpoint-new.pt").write_bytes(b"new checkpoint")
    (store.local_root / "latest.json").write_text('{"checkpoint":"checkpoint-new.pt"}')
    current = store.publish("current", include=["checkpoint-new.pt", "latest.json", "train.jsonl"])
    assert current["files"] == 3
    assert not (store.storage / "runs/proof/current/checkpoint.pt").exists()
    assert (store.storage / "runs/proof/previous/checkpoint.pt").is_file()
    assert previous["generation"] == "previous"
    store.local_root = store.local_root.with_name("selected-restore")
    store.restore("current", manifest_sha256=current["manifest_sha256"])
    assert json.loads((store.local_root / "latest.json").read_text())["checkpoint"] == "checkpoint-new.pt"


@pytest.mark.parametrize("include", [["missing"], ["latest.json", "latest.json"], []])
def test_invalid_file_selection_is_rejected(store: FilesystemStore, include: list[str]) -> None:
    with pytest.raises(ArtifactStoreError):
        store.publish("invalid", include=include)
