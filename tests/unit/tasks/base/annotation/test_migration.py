from __future__ import annotations

import os
from typing import Any

import pytest

from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.storage.migration import (
    Bundle,
    MigrationStore,
    describe_file,
    dry_run,
    imported_root,
)
from src.tasks.base.annotation.storage.migration import store as implementation
from src.tasks.base.annotation.storage.migration.files import read_file
from tests.support.tasks.annotation_migration import apply
from tests.support.tasks.annotation_migration import environment as environment


def test_dry_run_does_not_create_registry_or_touch_originals(environment: Any) -> None:
    layout, source, reader, plan = environment
    assert not layout.root.exists()
    before = {
        path: (path.read_bytes(), path.stat())
        for path in (source / "payload").iterdir()
    }
    assert plan.copy_payload_bytes == sum(len(value[0]) for value in before.values())
    assert plan == dry_run(
        layout,
        reader,
        root_id="old-campaign",
        source_root=source,
        mode="copy",
        max_files=2,
    )
    assert not layout.root.exists()
    for path, (payload, metadata) in before.items():
        assert path.read_bytes() == payload
        assert path.stat().st_ino == metadata.st_ino
        assert path.stat().st_mtime_ns == metadata.st_mtime_ns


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


def test_source_symlink_fifo_and_replacement_fail_closed(environment: Any) -> None:
    _, source, _, _ = environment
    (source / "link").symlink_to(source / "payload/a.bin")
    with pytest.raises((ValueError, OSError)):
        describe_file(source, "link", kind="source")
    os.mkfifo(source / "fifo")
    with pytest.raises(ValueError, match="regular files"):
        describe_file(source, "fifo", kind="source")
    with (
        pytest.raises(ValueError, match="changed during reading"),
        read_file(source, "payload/a.bin") as handle,
    ):
        assert handle.read(1)
        (source / "payload/a.bin").write_bytes(b"replacement")


def test_mode_and_root_boundaries_are_explicit(environment: Any) -> None:
    layout, source, reader, _ = environment
    with pytest.raises(ValueError, match="fixed annotation root"):
        dry_run(
            layout,
            reader,
            root_id="wrong",
            source_root=source,
            mode="in_place",
            max_files=2,
        )
    with pytest.raises(ValueError, match="disjoint"):
        dry_run(
            AnnotationLayout.testing(source),
            reader,
            root_id="wrong",
            source_root=source,
            mode="copy",
            max_files=2,
        )
    alias = source.with_name("alias")
    alias.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink-free"):
        dry_run(
            layout, reader, root_id="wrong", source_root=alias, mode="copy", max_files=2
        )


def test_unclosed_or_duplicate_bundle_cannot_be_planned(environment: Any) -> None:
    _, _, _, plan = environment
    payload = plan.bundle.model_dump()
    payload["files"] = (
        plan.bundle.files[0].model_copy(update={"dependencies": ("missing",)}),
    )
    with pytest.raises(ValueError, match="unlisted dependency"):
        Bundle.model_validate(payload)
    payload["files"] = (plan.bundle.files[0], plan.bundle.files[0])
    with pytest.raises(ValueError, match="unique, sorted"):
        Bundle.model_validate(payload)
