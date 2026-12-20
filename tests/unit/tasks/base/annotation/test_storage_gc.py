from __future__ import annotations

import pytest

from src.tasks.base.annotation.storage import (
    InventoryScope,
    inventory,
    plan_gc,
    save_dry_run,
)
from src.tasks.base.annotation.storage import gc as module
from src.tasks.base.annotation.storage.gc import GCRequest, GCStore
from tests.support.tasks.annotation_storage_gc import artifact, request
from tests.support.tasks.annotation_storage_gc import store as store


def test_new_gc_refuses_future_dated_dry_run(
    store: GCStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    item = artifact(store, "a")
    chosen = request(store)
    monkeypatch.setattr(module.time, "time_ns", lambda: 0)
    with pytest.raises(ValueError, match="future-dated"):
        store.execute(chosen, max_entries=100)
    assert store.layout.artifact_path(item.reference).is_file()
    assert not store.catalog.snapshot().retired


def test_gc_refuses_recreated_retired_paths_on_replay(store: GCStore) -> None:
    item = artifact(store, "a")
    chosen = request(store)
    store.execute(chosen, max_entries=100)
    path = store.layout.artifact_path(item.reference)
    path.write_bytes(b"new unrelated bytes")
    with pytest.raises(ValueError, match="recreated"):
        store.execute(chosen, max_entries=100)
    assert path.read_bytes() == b"new unrelated bytes"


def test_gc_requires_decision_limits_and_annotation_boundary(store: GCStore) -> None:
    artifact(store, "a")
    chosen = request(store)
    with pytest.raises(ValueError, match="reason"):
        store.execute(chosen.model_copy(update={"reason": " "}), max_entries=100)
    with pytest.raises(ValueError, match="entry budget"):
        store.execute(chosen, max_entries=1)
    with pytest.raises(ValueError, match="fixed annotation"):
        store._target(chosen.plan.model_copy(update={"role": "data"}))
    with pytest.raises(ValueError, match="storage evidence"):
        store._target(chosen.plan)


def test_gc_rejects_data_root_before_retiring_any_file(store: GCStore) -> None:
    from src.tasks.base.annotation.artifacts import data_reference

    managed = artifact(store, "a")
    dataset = store.layout.repository / "data" / "fixture"
    dataset.mkdir(parents=True)
    payload = dataset / "pixels.bin"
    payload.write_bytes(b"published pixels")
    store.catalog.register(
        managed.model_copy(update={"reference": data_reference(store.layout, payload)})
    )
    observed = inventory(
        store.layout,
        (
            InventoryScope(role="data", path="fixture"),
            InventoryScope(role="annotation", path="migration/staging"),
        ),
        max_entries=100,
    )
    refs = save_dry_run(store.catalog, observed, plan_gc(store.catalog, observed))
    chosen = GCRequest(
        inventory=refs[0],
        plan=refs[1],
        reason="explicit fixture decision cannot override root boundary",
    )
    with pytest.raises(ValueError, match="fixed annotation"):
        store.execute(chosen, max_entries=100)
    assert not store.catalog.snapshot().retired
    assert payload.read_bytes() == b"published pixels"
    assert store.layout.artifact_path(managed.reference).exists()
