from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from src.tasks.base.annotation.artifacts import (
    read_document,
)
from src.tasks.base.annotation.storage import (
    Protection,
)
from src.tasks.base.annotation.storage import gc as module
from src.tasks.base.annotation.storage.gc import GCReceipt, GCStore
from tests.support.tasks.annotation_storage_gc import artifact, request
from tests.support.tasks.annotation_storage_gc import store as store


def test_gc_counts_shared_inode_once_and_replays_receipt(
    store: GCStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = artifact(store, "a")
    path = store.layout.artifact_path(first.reference)
    second = artifact(store, "b", link=path)
    allocated = path.stat().st_blocks * 512
    chosen = request(store)
    saved = store.execute(chosen, max_entries=100)
    receipt = read_document(store.layout, saved, GCReceipt)
    assert receipt.removed == (first.reference, second.reference)
    assert receipt.unlinked_logical_bytes == first.reference.size_bytes * 2
    assert receipt.planned_reclaimable_allocated_bytes == allocated
    assert not path.exists()
    monkeypatch.setattr(module.time, "time_ns", lambda: 0)
    assert GCStore(store.layout).execute(chosen, max_entries=100) == saved
    with store.registry.transaction() as db:
        assert db.execute("SELECT count(*) FROM storage_gc_jobs").fetchone()[0] == 1
        assert [row[0] for row in db.execute("SELECT state FROM storage_retired")] == [
            "deleted",
            "deleted",
        ]


def test_competing_gc_decisions_cannot_retire_the_same_file_twice(
    store: GCStore,
) -> None:
    artifact(store, "a")
    chosen = request(store)

    def execute(reason: str):
        try:
            return store.execute(
                chosen.model_copy(update={"reason": reason}), max_entries=100
            )
        except ValueError as error:
            assert "new dry-run" in str(error)
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                execute, ("first explicit decision", "competing explicit decision")
            )
        )
    assert sum(result is not None for result in results) == 1
    with store.registry.transaction() as db:
        assert db.execute("SELECT count(*) FROM storage_gc_jobs").fetchone()[0] == 1


@pytest.mark.parametrize(
    "kind", ["active", "adoption", "training", "publication", "reader", "model"]
)
def test_gc_keeps_live_references_and_future_expiry(store: GCStore, kind: str) -> None:
    kept = artifact(store, "kept")
    future = artifact(store, "future", expires=2**63 - 1)
    stale = artifact(store, "stale")
    pin = Protection.model_validate(
        {
            "protection_id": "live",
            "kind": kind,
            "reason": "reader/owner is alive",
            "references": (kept.reference,),
        }
    )
    store.catalog.protect(pin)
    before = {
        item.reference.path: store.layout.artifact_path(item.reference).read_bytes()
        for item in (kept, future)
    }
    saved = store.execute(request(store), max_entries=100)
    assert read_document(store.layout, saved, GCReceipt).removed == (stale.reference,)
    assert {
        item.reference.path: store.layout.artifact_path(item.reference).read_bytes()
        for item in (kept, future)
    } == before


def test_gc_rechecks_reference_added_after_saved_dry_run(store: GCStore) -> None:
    item = artifact(store, "a")
    chosen = request(store)
    store.catalog.protect(
        Protection(
            protection_id="new-reader",
            kind="reader",
            reason="started after dry-run",
            references=(item.reference,),
        )
    )
    with pytest.raises(ValueError, match="references changed"):
        store.execute(chosen, max_entries=100)
    assert store.layout.artifact_path(item.reference).is_file()
    assert not store.catalog.snapshot().retired


@pytest.mark.parametrize("change", ["content", "hardlink", "symlink"])
def test_gc_rechecks_files_and_never_follows_replacements(
    store: GCStore, change: str
) -> None:
    item = artifact(store, "a")
    chosen = request(store)
    path = store.layout.artifact_path(item.reference)
    outside = store.layout.repository / "outside"
    outside.write_bytes(b"outside evidence")
    if change == "content":
        path.write_bytes(b"changed")
    elif change == "hardlink":
        os.link(path, path.with_name("extra"))
    else:
        path.unlink()
        path.symlink_to(outside)
    with pytest.raises(ValueError):
        store.execute(chosen, max_entries=100)
    assert outside.read_bytes() == b"outside evidence"
    assert not store.catalog.snapshot().retired


def test_reference_writer_cannot_pin_retired_path_during_unlink_gap(
    store: GCStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    item = artifact(store, "a")
    chosen = request(store)
    retired = Event()
    proceed = Event()
    original = store._retire

    def paused(*args, **kwargs):
        original(*args, **kwargs)
        retired.set()
        assert proceed.wait(120)

    monkeypatch.setattr(store, "_retire", paused)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(store.execute, chosen, max_entries=100)
        try:
            assert retired.wait(120)
            assert store.layout.artifact_path(item.reference).is_file()
            with pytest.raises(ValueError, match="retired"):
                store.catalog.protect(
                    Protection(
                        protection_id="too-late",
                        kind="reader",
                        reason="raced with GC",
                        references=(item.reference,),
                    )
                )
            with pytest.raises(ValueError, match="retired"):
                store.catalog.register(item)
        finally:
            proceed.set()
        future.result(timeout=120)


def test_reader_context_keeps_inputs_until_exit(store: GCStore) -> None:
    item = artifact(store, "a")
    artifact(store, "stale")
    pin = Protection(
        protection_id="reading",
        kind="reader",
        reason="native reader inputs",
        references=(item.reference,),
    )
    with store.catalog.reader(pin):
        receipt = read_document(
            store.layout, store.execute(request(store), max_entries=100), GCReceipt
        )
        assert item.reference not in receipt.removed
        assert store.layout.artifact_path(item.reference).read_bytes() == b"a" * 4096
    receipt = read_document(
        store.layout, store.execute(request(store), max_entries=100), GCReceipt
    )
    assert receipt.removed == (item.reference,)


@pytest.mark.parametrize("change", ["link", "ancestor"])
def test_retired_candidate_is_rechecked_immediately_before_unlink(
    store: GCStore, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    item = artifact(store, "a")
    chosen = request(store)
    target = store.layout.artifact_path(item.reference)
    original = store._retire
    outside = store.layout.repository / "outside"

    def retire(*args, **kwargs):
        original(*args, **kwargs)
        if change == "link":
            os.link(target, outside)
        else:
            target.parent.rename(outside)
            target.parent.symlink_to(outside, target_is_directory=True)

    monkeypatch.setattr(store, "_retire", retire)
    with pytest.raises(ValueError, match="links changed|symlinks"):
        store.execute(chosen, max_entries=100)
    retained = outside if change == "link" else outside / target.name
    assert retained.read_bytes() == b"a" * 4096
