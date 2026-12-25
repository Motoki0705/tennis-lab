from __future__ import annotations

import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace
from typing import Any

import pytest

from src.tasks.base.annotation.artifacts import (
    read_document,
    write_asset,
    write_document,
)
from src.tasks.base.annotation.contracts import ArtifactRef
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.resources import (
    BudgetStopped,
    CapacityUnavailable,
    ResourceManager,
    ResourceRequest,
)
from src.tasks.base.annotation.resources.contracts import BudgetResumption
from src.tasks.base.annotation.resources.measurements import (
    storage_usage,
)
from src.tasks.base.annotation.storage import (
    InventoryScope,
    ManagedArtifact,
    Retention,
    inventory,
    plan_gc,
)
from tests.support.tasks.annotation_resources import (
    attempt_is_protected,
    make_plan,
    manager,
    request,
    retained,
)
from tests.support.tasks.annotation_resources import (
    no_hardware_telemetry as no_hardware_telemetry,
)


@pytest.mark.parametrize("legacy_policy", [False, True])
@pytest.mark.parametrize("stop_budget", [False, True])
def test_observed_host_policy_reauthorization_preserves_scope_across_campaigns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    legacy_policy: bool,
    stop_budget: bool,
) -> None:
    from src.tasks.base.annotation.resources.contracts import ObservedHostSpacePolicy
    from src.tasks.base.annotation.resources.host_space import activate, current

    layout = AnnotationLayout.testing(tmp_path / "annotation")
    host = tmp_path / "host"
    host.mkdir()
    available = {"host": 15}
    monkeypatch.setattr(Path, "is_mount", lambda path: path == host)
    monkeypatch.setattr(
        os,
        "statvfs",
        lambda path: SimpleNamespace(
            f_bavail=available["host"] if Path(path) == host else 10**12,
            f_frsize=1,
        ),
    )
    first_plan = make_plan(layout, "first", minimum_free_bytes=100)
    second_plan = make_plan(layout, "second", minimum_free_bytes=100)
    guard = manager(layout, first_plan, free_space_mounts=(host,))
    original_scope = layout.artifact_path(guard.reference).read_bytes()
    baseline = layout.artifact_path(guard.scope.baseline).read_bytes()
    first = request(layout, first_plan, "first-job", stage="gpu", gpu=10, storage=20)
    second = request(layout, second_plan, "second-job", stage="gpu", gpu=20, storage=20)
    authorization = write_asset(
        layout, layout.path("resources", "approval.txt"), b"synthetic approval"
    )
    policies = tuple(
        write_document(
            layout,
            layout.path("resources", name + "-policy.json"),
            ObservedHostSpacePolicy(
                scope=guard.reference,
                plan=item.plan,
                mount=str(host),
                minimum_free_bytes=10,
                authorization=authorization,
                reason="authorize " + name,
            ),
        )
        for name, item in (("first", first), ("second", second))
    )
    if legacy_policy:
        # The pre-fix database has only the current-policy pointer, no history rows.
        guard.bind(first_plan)
        with guard.registry.transaction() as db:
            db.execute(
                "INSERT INTO observed_host_space_policies VALUES (?,?)",
                (
                    guard.scope.scope_id,
                    policies[0].canonical_bytes().decode(),
                ),
            )
    else:
        activate(guard, policies[0])
    changed_policy = write_document(
        layout,
        layout.path("resources", "changed-policy.json"),
        read_document(layout, policies[0], ObservedHostSpacePolicy).model_copy(
            update={"minimum_free_bytes": 1}
        ),
    )
    with pytest.raises(ValueError, match="immutable"):
        activate(guard, changed_policy)
    with guard.lease(first):
        if stop_budget:
            available["host"] = 9
            with pytest.raises(BudgetStopped):
                guard.watch()
        with pytest.raises(ValueError, match="stop and drain"):
            activate(guard, policies[1])
    assert guard.sample().gpu_charged_seconds == 10
    activate(guard, policies[1])
    activate(guard, policies[1])
    active_policy = current(guard)
    assert active_policy is not None and active_policy.plan == second.plan
    assert (guard.sample().stopped_reason is not None) == stop_budget
    available["host"] = 15
    if stop_budget:
        guard.resume(reason="explicit resume for second campaign")
    with guard.lease(second):
        pass
    assert guard.sample().gpu_charged_seconds == 30
    assert layout.artifact_path(guard.reference).read_bytes() == original_scope
    assert layout.artifact_path(guard.scope.baseline).read_bytes() == baseline
    with guard.registry.transaction() as db:
        history = db.execute(
            "SELECT reference FROM observed_host_space_history WHERE scope=?",
            (guard.scope.scope_id,),
        ).fetchall()
    assert {ArtifactRef.model_validate_json(row[0]) for row in history} == set(policies)
    with pytest.raises(ValueError, match="superseded"):
        activate(guard, policies[0])


def test_pending_and_cancelled_requests_retain_inputs_for_handoff(
    tmp_path: Path,
) -> None:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    plan = make_plan(layout)
    guard = manager(layout, plan)
    item = request(layout, plan, "pending")
    ref = write_asset(layout, layout.path("campaigns", "inputs", "media"), b"media")
    catalog = guard.storage.catalog
    catalog.register(
        ManagedArtifact(
            reference=ref,
            owner="fixture",
            stage="decode",
            kind="source",
            regenerable=False,
            retention=Retention(mode="expire", expires_at_ns=0, reason="fixture TTL"),
        )
    )

    def eligible() -> bool:
        observed = inventory(
            layout,
            (InventoryScope(role="annotation", path="campaigns/inputs"),),
            max_entries=100,
        )
        result: bool = next(
            row.eligible
            for row in plan_gc(catalog, observed).decisions
            if row.path == catalog.key(ref)
        )
        return result

    assert eligible()
    guard.submit(item, inputs=(ref,))
    assert not eligible()
    assert {
        item.plan,
        guard.reference,
        guard.scope.baseline,
        plan.selection,
        ref,
    } <= retained(guard)
    guard.cancel_pending(item, reason="deferred until explicit retry")
    assert not eligible()
    assert not attempt_is_protected(guard, item)


def test_failed_admission_and_recovery_keep_state_and_pins_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    plan = make_plan(layout)
    guard = manager(layout, plan)
    item = request(layout, plan, "attempt")
    ref = write_asset(layout, layout.path("campaigns", "inputs", "media"), b"media")
    guard.submit(item, inputs=(ref,))
    original_admit = guard.storage.admit

    def fail_admit(*args: object, **kwargs: object) -> None:
        original_admit(*args, **kwargs)  # type: ignore[arg-type]
        raise RuntimeError("admission commit failure")

    with monkeypatch.context() as patch:
        patch.setattr(guard.storage, "admit", fail_admit)
        with (
            pytest.raises(RuntimeError, match="admission commit failure"),
            guard.lease(item),
        ):
            pytest.fail("uncommitted admission launched work")
    assert guard._row(item)["state"] == "pending"
    assert not attempt_is_protected(guard, item)
    with guard.lease(item):
        assert attempt_is_protected(guard, item)
        guard._recover()
        assert guard._row(item)["state"] == "running"
    original_settle = guard.storage.settle

    def fail_settle(*args: object, **kwargs: object) -> None:
        original_settle(*args, **kwargs)  # type: ignore[arg-type]
        raise RuntimeError("settlement commit failure")

    with monkeypatch.context() as patch:
        patch.setattr(guard.storage, "settle", fail_settle)
        with pytest.raises(RuntimeError, match="settlement commit failure"):
            guard._recover()
    assert guard._row(item)["state"] == "running"
    assert attempt_is_protected(guard, item)
    guard._recover()
    assert guard._row(item)["state"] == "abandoned"
    assert not attempt_is_protected(guard, item)
    assert ref in retained(guard)


def test_budget_is_immutable_and_campaign_cannot_reset_it(tmp_path: Path) -> None:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    plan = make_plan(layout)
    first = manager(layout, plan)
    first.bind(plan)
    assert manager(layout, plan).reference == first.reference
    with pytest.raises(ValueError, match="immutable|existing|different"):
        manager(layout, plan, prepaid=1)
    with pytest.raises(ValueError, match="immutable|existing|different"):
        manager(layout, plan, free_space_mounts=(Path("/"),))
    other = ResourceManager.create(
        layout,
        scope_id="other",
        limits=first.scope.limits,
        roots=(layout.repository,),
        previously_allocated_bytes=0,
        previously_used_gpu_seconds=0.0,
        max_pending_per_stage=2,
    )
    with pytest.raises(ValueError, match="different budget scope"):
        other.bind(plan)
    with pytest.raises(ValueError, match="differs"):
        first.bind(make_plan(layout, "changed", gpu_seconds=200))


def test_pending_bound_and_immutable_request_identity(tmp_path: Path) -> None:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    plan = make_plan(layout)
    guard = manager(layout, plan, pending=1)
    a, b = request(layout, plan, "a"), request(layout, plan, "b")
    guard.submit(a)
    with pytest.raises(CapacityUnavailable, match="backlog"):
        guard.submit(b)
    with pytest.raises(ValueError, match="different"):
        guard.submit(a.model_copy(update={"pss_bytes": 2048}))
    guard.cancel_pending(a, reason="explicit fixture cancellation")
    guard.submit(b)
    assert guard.sample().pending_by_stage == {"review": 1}


def test_competing_campaigns_share_the_stage_capacity(tmp_path: Path) -> None:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    a, b = make_plan(layout, "a"), make_plan(layout, "b")
    guard = manager(layout, a)
    requests = [request(layout, plan, plan.campaign_id) for plan in (a, b)]
    for item in requests:
        guard.submit(item)
    barrier, release = Barrier(2), Event()

    def admit(item: ResourceRequest) -> bool:
        barrier.wait(timeout=120)
        try:
            with guard.lease(item):
                release.wait(timeout=1)
                return True
        except CapacityUnavailable:
            release.set()
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        result = list(pool.map(admit, requests))
    assert sorted(result) == [False, True]
    assert guard.sample().active_by_stage == {}


def test_measured_limit_latches_until_explicit_resume(tmp_path: Path) -> None:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    plan = make_plan(layout, additional_storage_bytes=1_000_000)
    guard = manager(layout, plan)
    added = layout.root / "large"
    added.write_bytes(b"x" * 1_100_000)
    assert guard.sample().stopped_reason == "additional storage budget reached"
    with pytest.raises(BudgetStopped, match="storage"):
        guard.resume(reason="still too large")
    added.unlink()
    item = request(layout, plan, "new")
    with pytest.raises(BudgetStopped), guard.lease(item):
        pytest.fail("latched stop ignored")
    reference = guard.resume(reason="removed the fixture's unreferenced output")
    resumption = read_document(layout, reference, BudgetResumption)
    assert resumption.scope == guard.reference
    assert resumption.reason == "removed the fixture's unreferenced output"
    assert (
        resumption.checked_sample.stopped_reason == "additional storage budget reached"
    )
    assert resumption.checked_sample.storage.additional_bytes < 1_000_000
    with guard.registry.transaction() as db:
        row = db.execute("SELECT * FROM resource_resumptions").fetchone()
    assert ArtifactRef.model_validate_json(row["reference"]) == reference
    assert row["scope"] == guard.scope.scope_id
    with guard.lease(item):
        pass


@pytest.mark.parametrize("boundary", ["evidence", "commit", "sample_cache"])
def test_resume_reason_and_stop_clear_survive_interruption_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    guard = manager(layout, make_plan(layout))
    original_scope = guard.scope.canonical_bytes()
    with guard.registry.transaction() as db:
        db.execute(
            "UPDATE resource_scopes SET stop_reason=? WHERE id=?",
            ("fixture maintenance", guard.scope.scope_id),
        )

    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("injected interruption")

    if boundary == "evidence":
        monkeypatch.setattr(
            "src.tasks.base.annotation.resources.scheduler.write_document", fail
        )
    elif boundary == "commit":
        with guard.registry.transaction() as db:
            db.execute(
                "CREATE TRIGGER fail_resume BEFORE UPDATE ON resource_scopes "
                "WHEN NEW.stop_reason IS NULL BEGIN "
                "SELECT RAISE(ABORT, 'injected interruption'); END"
            )
    else:
        monkeypatch.setattr(guard, "_record", fail)
    with pytest.raises((OSError, sqlite3.IntegrityError), match="injected"):
        guard.resume(reason="maintenance finished")

    with guard.registry.transaction() as db:
        stop = db.execute(
            "SELECT stop_reason FROM resource_scopes WHERE id=?",
            (guard.scope.scope_id,),
        ).fetchone()[0]
        rows = db.execute("SELECT reference FROM resource_resumptions").fetchall()
    if boundary == "sample_cache":
        assert stop is None and len(rows) == 1
        reference = ArtifactRef.model_validate_json(rows[0][0])
        resumption = read_document(layout, reference, BudgetResumption)
        assert resumption.reason == "maintenance finished"
        assert resumption.scope == guard.reference
        assert resumption.checked_sample.stopped_reason == "fixture maintenance"
    else:
        assert stop == "fixture maintenance" and rows == []
    assert guard.scope.canonical_bytes() == original_scope


def test_lost_dispatch_before_attach_is_terminal_and_charged_once(
    tmp_path: Path,
) -> None:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    plan = make_plan(layout)
    guard = manager(layout, plan)
    item = request(layout, plan, "abandoned", stage="gpu", gpu=4.0)
    with guard.lease(item):
        pass
    assert guard.sample().gpu_charged_seconds == 4
    assert guard.sample().gpu_charged_seconds == 4
    with pytest.raises(CapacityUnavailable, match="terminal"), guard.lease(item):
        pytest.fail("same attempt executed again")


def test_completed_allocation_invalidates_cached_storage_before_admission(
    tmp_path: Path,
) -> None:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    plan = make_plan(layout, additional_storage_bytes=1_000_000)
    guard = manager(layout, plan)
    first = request(layout, plan, "writer", stage="decode", storage=500_000)
    next_item = request(layout, plan, "reader", stage="review")
    with guard.lease(first):
        (layout.root / "fixture-oversized-output").write_bytes(b"x" * 1_100_000)
    with pytest.raises(BudgetStopped, match="storage"), guard.lease(next_item):
        pytest.fail("completed writes were omitted from cached storage")


def test_slow_inventory_does_not_block_watchdog_or_release_unmeasured_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    plan = make_plan(layout, additional_storage_bytes=1_000_000)
    guard = manager(layout, plan)
    first = request(layout, plan, "writer", stage="decode", storage=500_000)
    with guard.lease(first):
        (layout.root / "oversized").write_bytes(b"x" * 1_100_000)
    entered, release = Event(), Event()

    def slow(*args: object, **kwargs: object):
        entered.set()
        assert release.wait(timeout=120)
        return storage_usage(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        "src.tasks.base.annotation.resources.scheduler.storage_usage", slow
    )
    later = request(layout, plan, "reader", stage="review")

    def admit() -> None:
        with guard.lease(later):
            pytest.fail("unmeasured oversized output released capacity")

    with ThreadPoolExecutor(max_workers=2) as pool:
        full = pool.submit(guard.sample)
        assert entered.wait(timeout=2)
        try:
            started = time.monotonic()
            watch = guard.watch()
            assert watch is not None
            assert time.monotonic() - started < 1
            assert watch.gpu.status == "unavailable"
            waiting = pool.submit(admit)
            assert not waiting.done()
        finally:
            release.set()
        assert (
            full.result(timeout=120).stopped_reason == "additional storage budget reached"
        )
        with pytest.raises(BudgetStopped):
            waiting.result(timeout=5)
