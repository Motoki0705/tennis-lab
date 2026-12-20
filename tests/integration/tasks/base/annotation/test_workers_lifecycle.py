from __future__ import annotations

import sqlite3

import pytest

from src.tasks.base.annotation.artifacts import (
    write_asset,
)
from src.tasks.base.annotation.resources import (
    CapacityUnavailable,
)
from src.tasks.base.annotation.workers.pool import WorkerPool
from tests.support.tasks.annotation_workers import (
    Setup,
)
from tests.support.tasks.annotation_workers import (
    no_hardware_telemetry as no_hardware_telemetry,
)
from tests.support.tasks.annotation_workers import resource_pool as resource_pool
from tests.support.tasks.annotation_workers import setup as setup


def test_repeated_registration_keeps_exact_pin_without_duplicate_protection(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = setup.pool()
    pool.register(setup.request)
    original = pool.ledger.storage.catalog.snapshot().digest

    def unexpected(*args: object, **kwargs: object) -> None:
        raise AssertionError("existing immutable protection must not be rewritten")

    with monkeypatch.context() as patch:
        patch.setattr(pool.ledger.storage.catalog, "protect", unexpected)
        pool.register(setup.request)
    assert pool.ledger.storage.catalog.snapshot().digest == original
    setup.adapter.dependencies = (
        write_asset(setup.layout, setup.layout.path("campaigns", "different"), b"new"),
    )
    with pytest.raises(ValueError, match="protection changed"):
        pool.register(setup.request)
    assert pool.ledger.storage.catalog.snapshot().digest == original


def test_stop_recovers_interrupted_pending_cancellation(
    setup: Setup, resource_pool: WorkerPool, monkeypatch: pytest.MonkeyPatch
) -> None:
    resources = resource_pool.resources
    assert resources is not None

    def temporarily_full(_request):
        raise CapacityUnavailable("fixture PSS reservations do not fit")

    with monkeypatch.context() as patch:
        patch.setattr(resources, "_admit", temporarily_full)
        with pytest.raises(CapacityUnavailable, match="PSS reservations"):
            resource_pool.start(setup.request)
    with resource_pool.ledger.registry.transaction() as db:
        db.execute(
            "CREATE TRIGGER interrupt_cancel BEFORE INSERT ON worker_attempts "
            "WHEN NEW.state='cancelled' "
            "BEGIN SELECT RAISE(ABORT, 'interrupted cancellation'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="interrupted cancellation"):
        resource_pool.stop(setup.request, reason="original cancellation")
    with resource_pool.ledger.registry.transaction() as db:
        db.execute("DROP TRIGGER interrupt_cancel")
    assert resources.status()["requests"][0]["state"] == "cancelled"
    assert resource_pool.ledger.task(setup.request.work_id)["state"] == "ready"
    stopped = resource_pool.stop(setup.request, reason="recover cancellation")
    assert (stopped["state"], stopped["reason"]) == (
        "cancelled",
        "original cancellation",
    )
    assert setup.launches() == 0
