from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    write_asset,
)
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.storage import (
    InventoryScope,
    ManagedArtifact,
    Retention,
    inventory,
    plan_gc,
    save_dry_run,
)
from src.tasks.base.annotation.storage.gc import GCRequest, GCStore


@pytest.fixture
def store(tmp_path: Path) -> GCStore:
    return GCStore(AnnotationLayout.testing(tmp_path / "annotation"))


def artifact(
    store: GCStore, name: str, *, link: Path | None = None, expires: int = 0
) -> ManagedArtifact:
    path = store.layout.path("migration_staging", name)
    if link is None:
        ref = write_asset(store.layout, path, name.encode() * 4096)
    else:
        os.link(link, path)
        ref = annotation_reference(store.layout, path)
    managed = ManagedArtifact(
        reference=ref,
        owner="fixture",
        stage="decode",
        kind="cache",
        regenerable=True,
        retention=Retention(
            mode="expire", expires_at_ns=expires, reason="synthetic cache TTL"
        ),
    )
    store.catalog.register(managed)
    return managed


def request(store: GCStore) -> GCRequest:
    observed = inventory(
        store.layout,
        (InventoryScope(role="annotation", path="migration/staging"),),
        max_entries=100,
    )
    refs = save_dry_run(store.catalog, observed, plan_gc(store.catalog, observed))
    return GCRequest(
        inventory=refs[0],
        plan=refs[1],
        reason="Delete only the reviewed synthetic expired files",
    )
