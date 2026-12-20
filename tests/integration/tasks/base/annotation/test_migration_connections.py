from __future__ import annotations

from typing import Any

import pytest

from src.tasks.base.annotation.storage.migration import (
    MigrationStore,
    imported_root,
)
from src.tasks.base.annotation.storage.migration import store as implementation
from tests.support.tasks.annotation_migration import apply
from tests.support.tasks.annotation_migration import environment as environment


def test_source_change_during_copy_prevents_publication(
    environment: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout, source, reader, plan = environment
    store = MigrationStore(layout)
    original_copy = implementation.copy_file

    def change_source(*args: Any, **kwargs: Any) -> None:
        original_copy(*args, **kwargs)
        (source / "payload/a.bin").write_bytes(b"concurrently changed")

    monkeypatch.setattr(implementation, "copy_file", change_source)
    with pytest.raises(ValueError, match="differs from dry-run"):
        apply(store, plan, reader)
    with pytest.raises(ValueError, match="no completed import"):
        imported_root(layout, plan.root_id, reader)


def test_extra_staging_content_is_not_published(environment: Any) -> None:
    layout, _, reader, plan = environment
    store = MigrationStore(layout)
    staging = layout.path("migration_staging", plan.sha256, "root")
    staging.mkdir(parents=True)
    (staging / "unplanned").write_bytes(b"not selected")
    with pytest.raises(ValueError, match="entry budget|unplanned"):
        apply(store, plan, reader)
    assert not layout.path("migration_archive", plan.sha256, "root").exists()
