from __future__ import annotations

import json
import sqlite3
import sys

import pytest

from src.tasks.base.annotation.artifacts import (
    write_asset,
)
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import CampaignPlan
from src.tasks.base.annotation.resources import (
    BudgetLimits,
    CapacityUnavailable,
    ResourceManager,
)
from src.tasks.base.annotation.storage import (
    StorageCatalog,
)
from src.tasks.base.annotation.workers.pool import WorkerPool
from tests.support.tasks.annotation_workers import (
    Setup,
    protected,
)
from tests.support.tasks.annotation_workers import (
    no_hardware_telemetry as no_hardware_telemetry,
)
from tests.support.tasks.annotation_workers import resource_pool as resource_pool
from tests.support.tasks.annotation_workers import setup as setup


def test_input_protection_failure_rolls_back_worker_registration(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = setup.pool()
    original = StorageCatalog.protect

    def fail(self: StorageCatalog, record: object, **kwargs: object) -> None:
        original(self, record, **kwargs)  # type: ignore[arg-type]
        raise RuntimeError("storage commit failure")

    with monkeypatch.context() as patch:
        patch.setattr(StorageCatalog, "protect", fail)
        with pytest.raises(RuntimeError, match="storage commit failure"):
            pool.register(setup.request)
    with pytest.raises(KeyError):
        pool.ledger.task(setup.request.work_id)
    assert protected(pool) == set()
    pool.register(setup.request)
    assert setup.request.payload in protected(pool)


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


@pytest.mark.parametrize(
    ("stopped", "failure", "quota", "expected"),
    [
        ("timed_out", None, False, "timed_out"),
        ("timed_out", "usage limit", True, "quota"),
        ("timed_out", "external service unavailable", False, "failed"),
        ("cancelled", "usage limit", True, "cancelled"),
    ],
)
def test_timeout_does_not_hide_preceding_service_errors(
    stopped: str,
    failure: str | None,
    quota: bool,
    expected: str,
) -> None:
    from src.tasks.base.annotation.workers.supervisor import exit_status

    state, reason = exit_status(
        stopped, "supervisor stop", 124, ("thread", False, failure, quota)
    )
    assert state == expected
    assert reason == (failure if expected in {"failed", "quota"} else "supervisor stop")


def test_supervisor_test_clock_is_rejected_before_production_admission(
    setup: Setup,
) -> None:
    production_layout = AnnotationLayout(
        setup.layout.repository,
        setup.layout.repository / "outputs/chat_annotation",
        "production",
    )
    plan = setup.plan.model_copy(
        update={"annotation_root": str(production_layout.root)}
    )
    with pytest.raises(ValueError, match="test commands/clocks are forbidden"):
        WorkerPool(production_layout, plan, (setup.adapter,), test_clock=True)


def test_worker_budget_admission_precedes_process_launch(setup: Setup) -> None:
    raw = setup.plan.model_dump(mode="json")
    raw["resources"]["minimum_free_bytes"] = 1
    plan = CampaignPlan.model_validate_json(json.dumps(raw))
    resources = ResourceManager.create(
        setup.layout,
        scope_id="workers",
        limits=BudgetLimits.from_budget(plan.resources),
        roots=(setup.layout.repository,),
        previously_allocated_bytes=0,
        previously_used_gpu_seconds=0.0,
        max_pending_per_stage=2,
    )
    pool = WorkerPool(
        setup.layout,
        plan,
        (setup.adapter,),
        test_command=(sys.executable, str(setup.script)),
        resources=resources,
        worker_pss_bytes=30 * 1024**3,
        worker_storage_bytes=0,
    )
    with pytest.raises(CapacityUnavailable, match="PSS"):
        pool.start(setup.request)
    assert setup.launches() == 0
    assert resources.status()["requests"][0]["reason"] == "PSS reservations do not fit"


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
