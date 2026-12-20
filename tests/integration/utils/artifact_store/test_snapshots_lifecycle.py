from __future__ import annotations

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
