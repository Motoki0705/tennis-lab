from __future__ import annotations

import multiprocessing
import os
import signal
import sqlite3
from concurrent.futures import ThreadPoolExecutor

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


@pytest.mark.parametrize(
    "phase",
    [
        "retire_before",
        "retire_after",
        "unlink_before",
        "unlink_after",
        "finish_after",
        "receipt_before",
        "receipt_after",
    ],
)
def test_sigkill_gc_resumes_journal_without_duplicate_unlink(
    store: GCStore, phase: str
) -> None:
    first = artifact(store, "a")
    artifact(store, "b", link=store.layout.artifact_path(first.reference))
    chosen = request(store)

    def killed_run() -> None:
        def stop() -> None:
            os.kill(os.getpid(), signal.SIGKILL)

        with pytest.MonkeyPatch.context() as patch:
            if phase.startswith("retire"):
                original_retire = GCStore._retire

                def retire(self, *args, **kwargs):
                    if phase == "retire_before":
                        stop()
                    original_retire(self, *args, **kwargs)
                    stop()

                patch.setattr(GCStore, "_retire", retire)
            elif phase.startswith("unlink"):
                original_unlink = os.unlink

                def unlink(name, *args, **kwargs):
                    selected = name == "a" and "dir_fd" in kwargs
                    if selected and phase == "unlink_before":
                        stop()
                    original_unlink(name, *args, **kwargs)
                    if selected:
                        stop()

                patch.setattr(os, "unlink", unlink)
            elif phase == "finish_after":
                original_finish = GCStore._finish

                def finish(self, *args, **kwargs):
                    original_finish(self, *args, **kwargs)
                    stop()

                patch.setattr(GCStore, "_finish", finish)
            else:
                original_write = module.write_document

                def write(layout, path, document):
                    if isinstance(document, GCReceipt) and phase == "receipt_before":
                        stop()
                    result = original_write(layout, path, document)
                    if isinstance(document, GCReceipt):
                        stop()
                    return result

                patch.setattr(module, "write_document", write)
            GCStore(store.layout).execute(chosen, max_entries=100)

    process = multiprocessing.get_context("fork").Process(target=killed_run)
    process.start()
    process.join(120)
    if process.is_alive():
        process.kill()
        process.join(120)
        pytest.fail("GC failpoint process did not finish")
    assert process.exitcode == -signal.SIGKILL
    resumed = GCStore(store.layout)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(lambda _: resumed.execute(chosen, max_entries=100), range(2))
        )
    assert results[0] == results[1]
    assert len(read_document(store.layout, results[0], GCReceipt).removed) == 2
    with sqlite3.connect(store.layout.registry) as db:
        assert db.execute("SELECT count(*) FROM storage_gc_jobs").fetchone()[0] == 1


def test_killed_reader_is_not_expired_automatically(store: GCStore) -> None:
    item = artifact(store, "a")
    artifact(store, "stale")
    pin = Protection(
        protection_id="killed-reader",
        kind="reader",
        reason="must explicitly reconcile dead reader",
        references=(item.reference,),
    )

    def read_then_die() -> None:
        with store.catalog.reader(pin):
            os.kill(os.getpid(), signal.SIGKILL)

    process = multiprocessing.get_context("fork").Process(target=read_then_die)
    process.start()
    process.join(120)
    if process.is_alive():
        process.kill()
        process.join(120)
        pytest.fail("reader failpoint process did not finish")
    assert process.exitcode == -signal.SIGKILL
    receipt = read_document(
        store.layout, store.execute(request(store), max_entries=100), GCReceipt
    )
    assert item.reference not in receipt.removed
    assert pin in store.catalog.snapshot().protections
