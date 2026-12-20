from __future__ import annotations

import pytest

from src.tasks.base.annotation.storage.gc import GCStore
from tests.support.tasks.annotation_storage_gc import artifact, request
from tests.support.tasks.annotation_storage_gc import store as store


def test_gc_refuses_recreated_retired_paths_on_replay(store: GCStore) -> None:
    item = artifact(store, "a")
    chosen = request(store)
    store.execute(chosen, max_entries=100)
    path = store.layout.artifact_path(item.reference)
    path.write_bytes(b"new unrelated bytes")
    with pytest.raises(ValueError, match="recreated"):
        store.execute(chosen, max_entries=100)
    assert path.read_bytes() == b"new unrelated bytes"
