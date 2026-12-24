from __future__ import annotations

import multiprocessing
import os
import signal
import sqlite3
from typing import Any

import pytest

from src.tasks.base.annotation.storage.migration import (
    MigrationReceipt,
    MigrationStore,
    imported_root,
)
from src.tasks.base.annotation.storage.migration import files as file_implementation
from src.tasks.base.annotation.storage.migration import store as implementation
from tests.support.tasks.annotation_migration import apply
from tests.support.tasks.annotation_migration import environment as environment


@pytest.mark.parametrize("interruptions", [1, 2])
def test_sigkill_partial_recovery_stays_within_copy_budget(
    environment: Any, monkeypatch: pytest.MonkeyPatch, interruptions: int
) -> None:
    layout, source, reader, plan = environment
    store = MigrationStore(layout)
    staging = layout.path("migration_staging", plan.sha256, "root")
    partials = staging.parent / "partials"
    completed = staging / plan.bundle.files[0].path
    other_partial = layout.path("migration_staging", "other-plan", "partials", "tmp")
    other_partial.parent.mkdir(parents=True)
    other_partial.write_bytes(b"another plan owns this")
    original_temporary = file_implementation.tempfile.NamedTemporaryFile

    def interrupted_copy() -> None:
        def temporary(*args: Any, **kwargs: Any) -> Any:
            output = original_temporary(*args, **kwargs)
            if completed.exists():
                write = output.write

                def interrupted_write(block: bytes) -> int:
                    write(block[: len(block) // 2])
                    output.flush()
                    os.fsync(output.fileno())
                    os.kill(os.getpid(), signal.SIGKILL)
                    raise AssertionError("SIGKILL must not return")

                monkeypatch.setattr(output, "write", interrupted_write)
            return output

        monkeypatch.setattr(file_implementation.tempfile, "NamedTemporaryFile", temporary)
        apply(store, plan, reader)

    for _ in range(interruptions):
        process = multiprocessing.get_context("fork").Process(target=interrupted_copy)
        process.start()
        try:
            process.join(120)
            assert process.exitcode == -signal.SIGKILL
        finally:
            if process.is_alive():
                process.kill()
                process.join(120)
        assert completed.read_bytes() == (source / plan.bundle.files[0].path).read_bytes()
        leftovers = list(partials.iterdir())
        assert len(leftovers) == 1
        assert 0 < leftovers[0].stat().st_size < plan.bundle.files[1].size_bytes

    completed_inode = completed.stat().st_ino
    peak_payload = 0

    def budgeted_temporary(*args: Any, **kwargs: Any) -> Any:
        output = original_temporary(*args, **kwargs)
        write = output.write

        def budgeted_write(block: bytes) -> int:
            nonlocal peak_payload
            count: int = write(block)
            output.flush()
            payload = sum(
                path.stat().st_size
                for path in staging.parent.rglob("*")
                if path.is_file()
            )
            peak_payload = max(peak_payload, payload)
            assert payload <= plan.copy_payload_bytes
            return count

        monkeypatch.setattr(output, "write", budgeted_write)
        return output

    monkeypatch.setattr(
        file_implementation.tempfile, "NamedTemporaryFile", budgeted_temporary
    )
    apply(MigrationStore(layout), plan, reader)
    root = imported_root(layout, plan.root_id, reader)
    assert reader.inspect(root) == reader.inspect(source) == plan.bundle
    assert (root / plan.bundle.files[0].path).stat().st_ino == completed_inode
    assert peak_payload == plan.copy_payload_bytes
    assert list(partials.iterdir()) == []
    assert other_partial.read_bytes() == b"another plan owns this"


@pytest.mark.parametrize("phase", ["receipt_before", "receipt_after", "transaction", "commit_after"])
def test_sigkill_at_migration_publication_boundaries(environment: Any, phase: str) -> None:
    from concurrent.futures import ThreadPoolExecutor

    layout, source, reader, plan = environment
    store = MigrationStore(layout)
    before = reader.inspect(source)

    def killed_run() -> None:
        def stop() -> None:
            os.kill(os.getpid(), signal.SIGKILL)

        with pytest.MonkeyPatch.context() as patch:
            if phase.startswith("receipt"):
                original = implementation.write_document

                def write(layout, path, document):
                    if isinstance(document, MigrationReceipt) and phase == "receipt_before":
                        stop()
                    result = original(layout, path, document)
                    if isinstance(document, MigrationReceipt):
                        stop()
                    return result

                patch.setattr(implementation, "write_document", write)
            elif phase == "transaction":
                original_protect = store.catalog.protect

                def protect(*args, **kwargs):
                    original_protect(*args, **kwargs)
                    stop()

                patch.setattr(store.catalog, "protect", protect)
            else:
                original_publish = store._publish

                def publish(*args, **kwargs):
                    original_publish(*args, **kwargs)
                    stop()

                patch.setattr(store, "_publish", publish)
            apply(store, plan, reader)

    process = multiprocessing.get_context("fork").Process(target=killed_run)
    process.start()
    process.join(120)
    if process.is_alive():
        process.kill()
        process.join(120)
        pytest.fail("migration failpoint process did not finish")
    assert process.exitcode == -signal.SIGKILL
    with sqlite3.connect(layout.registry) as database:
        rows = database.execute("SELECT * FROM storage_imported_roots").fetchall()
        assert bool(rows) == (phase == "commit_after")
    with ThreadPoolExecutor(max_workers=2) as pool:
        receipts = list(pool.map(lambda _: apply(MigrationStore(layout), plan, reader), range(2)))
    assert receipts[0] == receipts[1]
    assert reader.inspect(source) == before
    assert reader.inspect(imported_root(layout, plan.root_id, reader)) == before
    assert len(store.catalog.snapshot().protections) == 1
