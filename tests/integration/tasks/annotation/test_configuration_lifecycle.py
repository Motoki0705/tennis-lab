from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from src.tasks.annotation.configuration import (
    Configuration,
    ExistingBudget,
    NewBudget,
    configure,
    configure_local_videos,
)
from src.tasks.annotation.contracts import Runtime
from src.tasks.annotation.controller import Controller
from src.tasks.base.annotation.artifacts import (
    read_document,
    write_document,
)
from src.tasks.base.annotation.contracts import ArtifactRef
from src.tasks.base.annotation.plan import (
    CampaignPlan,
    CollectionCounts,
    file_digest,
)
from src.tasks.base.annotation.resources import ResourceManager
from src.utils.paths import PROJECT_ROOT
from tests.support.tasks.annotation_configuration import Example
from tests.support.tasks.annotation_configuration import example as example
from tests.support.tasks.annotation_resources import (
    no_hardware_telemetry as no_hardware_telemetry,
)
from tests.support.tasks.local_annotation import local_configuration


@pytest.mark.parametrize("input_kind", ["prediction", "blank"])
def test_configuration_freezes_inputs_without_launching_or_resetting(
    example: Example, monkeypatch: pytest.MonkeyPatch, input_kind: str,
) -> None:
    if input_kind == "blank":
        from src.tasks.annotation import reviews
        from src.tasks.annotation.contracts import LocalAnnotationRuntime
        from src.tasks.annotation.local_videos import LocalVideoConfigurationReceipt
        from src.tasks.ball_detection.annotation.inference import BallPredictionAdapter
        from src.tasks.base.annotation.collection.service import Collection
        from src.tasks.base.annotation.plan import LocalAnnotationPlan
        from src.tasks.base.annotation.predictions import Predictions
        from src.tasks.base.annotation.workers.ledger import WorkerLedger

        def forbidden(*_args: Any, **_kwargs: Any) -> None:
            pytest.fail("blank annotation must not collect, screen or infer")

        monkeypatch.setattr(Collection, "acquire", forbidden)
        monkeypatch.setattr(Collection, "select", forbidden)
        monkeypatch.setattr(Predictions, "completed", forbidden)
        monkeypatch.setattr(Predictions, "run", forbidden)
        monkeypatch.setattr(BallPredictionAdapter, "produce", forbidden)
        data = local_configuration(example.layout)
        first = configure_local_videos(example.layout, data)
        receipt = read_document(example.layout, first, LocalVideoConfigurationReceipt)
        runtime = read_document(example.layout, receipt.runtime, LocalAnnotationRuntime)
        plan = read_document(example.layout, receipt.plan, LocalAnnotationPlan)
        resources = ResourceManager(example.layout, receipt.scope)
        inode = example.layout.artifact_path(resources.scope.baseline).stat().st_ino
        with resources.registry.transaction() as db:
            db.execute("UPDATE resource_scopes SET stop_reason='keep stopped'")
        assert configure_local_videos(example.layout, data) == first
        assert example.layout.artifact_path(resources.scope.baseline).stat().st_ino == inode
        assert resources.scope.previously_allocated_bytes == 123
        assert runtime.plan == receipt.plan and runtime.scope == receipt.scope
        assert len(reviews.requests(example.layout, plan, receipt.plan)) == 2
        with WorkerLedger(example.layout).registry.transaction() as db:
            assert db.execute("SELECT count(*) FROM campaigns").fetchone()[0] == 1
            assert db.execute("SELECT count(*) FROM worker_tasks WHERE state='ready'").fetchone()[0] == 2
            assert db.execute("SELECT count(*) FROM worker_attempts").fetchone()[0] == 0
            assert db.execute("SELECT count(*) FROM annotation_tasks").fetchone()[0] == 0
            assert db.execute("SELECT count(*) FROM local_annotation_inputs").fetchone()[0] == 2
            assert db.execute("SELECT stop_reason FROM resource_scopes").fetchone()[0] == "keep stopped"
            assert not db.execute("SELECT name FROM sqlite_master WHERE name='annotation_predictions'").fetchall()
        return
    ref = configure(example.layout, example.configuration)
    receipt = example.receipt(ref)
    runtime = read_document(example.layout, receipt.runtime, Runtime)
    assert runtime.plan == receipt.plan and runtime.scope == receipt.scope
    resources = ResourceManager(example.layout, receipt.scope)
    baseline = example.layout.artifact_path(resources.scope.baseline)
    inode = baseline.stat().st_ino
    assert configure(example.layout, example.configuration) == ref
    assert baseline.stat().st_ino == inode
    assert resources.scope.previously_used_gpu_seconds == 7
    assert resources.scope.previously_allocated_bytes == 1024
    controller = Controller(example.layout, runtime)
    assert controller.status()["state"] == "pending"
    assert controller.status()["stages"] == []
    assert not (example.layout.repository / ".training_queue").exists()


def test_configuration_freezes_extra_free_space_mount_without_scanning_it(
    example: Example,
) -> None:
    assert isinstance(example.configuration.budget, NewBudget)
    configured = example.configuration.model_copy(
        update={
            "budget": example.configuration.budget.model_copy(
                update={"free_space_mounts": ("/",)}
            )
        }
    )
    reference = configure(example.layout, configured)
    receipt = example.receipt(reference)
    guard = ResourceManager(example.layout, receipt.scope)
    assert guard.scope.free_space_mounts == ("/",)
    assert guard.scope.roots == (str(example.layout.repository),)
    for line in (
        example.layout.artifact_path(guard.scope.baseline).read_text().splitlines()
    ):
        assert Path(json.loads(line)[3]).is_relative_to(example.layout.repository)
    assert configure(example.layout, configured) == reference


@pytest.mark.parametrize("remove_file", [False, True])
def test_reuse_retains_file_roots_baseline_and_stop(
    example: Example, remove_file: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    external = example.layout.repository.with_name(
        example.layout.repository.name + ".wal"
    )
    external.write_bytes(b"original allocation" * 1024)
    assert isinstance(example.configuration.budget, NewBudget)
    configured = example.configuration.model_copy(
        update={
            "budget": example.configuration.budget.model_copy(
                update={"roots": (*example.configuration.budget.roots, str(external))}
            )
        }
    )
    first_ref = configure(example.layout, configured)
    first = example.receipt(first_ref)
    resources = ResourceManager(example.layout, first.scope)
    baseline = resources.scope.baseline
    inode = example.layout.artifact_path(baseline).stat().st_ino
    if remove_file:
        external.unlink()
    else:
        with external.open("ab") as handle:
            handle.write(b"added allocation" * 1024)
    with resources.registry.transaction() as db:
        db.execute(
            "UPDATE resource_scopes SET stop_reason='existing stop' WHERE id='shared'"
        )
    # Replaying the original create request must also reuse its existing scope.
    assert configure(example.layout, configured) == first_ref

    def no_new_baseline(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("scope reuse must not create a new baseline")

    monkeypatch.setattr(ResourceManager, "create", no_new_baseline)
    second = configured.model_copy(
        update={
            "plan": configured.plan.model_copy(update={"campaign_id": "next"}),
            "budget": ExistingBudget(scope=first.scope),
        }
    )
    receipt = example.receipt(configure(example.layout, second))
    reused = ResourceManager(example.layout, receipt.scope)
    assert receipt.scope == first.scope
    assert reused.scope == resources.scope
    assert reused.scope.baseline == baseline
    assert example.layout.artifact_path(baseline).stat().st_ino == inode
    sample = reused.sample()
    assert sample.stopped_reason == "existing stop"
    assert sample.gpu_charged_seconds == 7
    assert sample.storage.additional_bytes >= 1024


def test_next_campaign_reuses_stopped_scope_and_cumulative_usage(
    example: Example,
) -> None:
    first = example.receipt(configure(example.layout, example.configuration))
    resources = ResourceManager(example.layout, first.scope)
    with resources.registry.transaction() as db:
        db.execute(
            "UPDATE resource_scopes SET stop_reason='fixture stop' WHERE id='shared'"
        )
    second = example.configuration.model_copy(
        update={
            "plan": example.configuration.plan.model_copy(
                update={"campaign_id": "next"}
            ),
            "budget": ExistingBudget(scope=first.scope),
        }
    )
    receipt = example.receipt(configure(example.layout, second))
    assert receipt.scope == first.scope
    assert receipt.plan != first.plan
    assert (
        ResourceManager(example.layout, receipt.scope).scope.previously_used_gpu_seconds
        == 7
    )
    with resources.registry.transaction() as db:
        assert (
            db.execute(
                "SELECT stop_reason FROM resource_scopes WHERE id='shared'"
            ).fetchone()[0]
            == "fixture stop"
        )
        assert [
            row[0] for row in db.execute("SELECT scope FROM resource_campaigns")
        ] == ["shared", "shared"]
    assert len(list(example.layout.path("resources").glob("*/baseline.jsonl"))) == 1


def test_frozen_configuration_cannot_change_or_rebaseline(example: Example) -> None:
    ref = configure(example.layout, example.configuration)
    receipt = example.receipt(ref)
    resources = ResourceManager(example.layout, receipt.scope)
    inode = example.layout.artifact_path(resources.scope.baseline).stat().st_ino
    changed = example.configuration.model_copy(
        update={
            "plan": example.configuration.plan.model_copy(
                update={
                    "counts": CollectionCounts(
                        channels=2, videos_per_channel=1, max_clips_per_video=1
                    )
                }
            )
        }
    )
    with pytest.raises(ValueError, match="immutable"):
        configure(example.layout, changed)
    assert example.layout.artifact_path(resources.scope.baseline).stat().st_ino == inode
    assert configure(example.layout, example.configuration) == ref


@pytest.mark.parametrize("action", ["create", "reuse"])
def test_campaign_binding_conflict_allows_corrected_configuration(
    example: Example, action: str
) -> None:
    original = example.configuration
    assert isinstance(original.budget, NewBudget)
    first = example.receipt(configure(example.layout, original))
    resources = ResourceManager(example.layout, first.scope)
    plan = original.plan.model_copy(update={"campaign_id": "next"})
    resources.bind(plan)
    other_budget = original.budget.model_copy(update={"scope_id": "other"})
    other = example.receipt(
        configure(
            example.layout,
            original.model_copy(
                update={
                    "plan": original.plan.model_copy(update={"campaign_id": "other"}),
                    "budget": other_budget,
                }
            ),
        )
    )
    conflicting = original.model_copy(
        update={
            "plan": plan,
            "budget": other_budget if action == "create" else ExistingBudget(scope=other.scope),
        }
    )
    with pytest.raises(ValueError, match="different budget scope or plan"):
        configure(example.layout, conflicting)
    assert not example.layout.path("campaigns", "next").exists()
    corrected = original.model_copy(
        update={"plan": plan, "budget": ExistingBudget(scope=first.scope)}
    )
    receipt = example.receipt(configure(example.layout, corrected))
    assert receipt.scope == first.scope
    assert read_document(example.layout, receipt.request, Configuration) == corrected


@pytest.mark.parametrize("boundary", ["request.json", "runtime.json"])
def test_interrupted_configuration_recovers_the_original_scope(
    example: Example, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    import src.tasks.annotation.configuration as module

    original = module.write_document

    def interrupted(layout: Any, path: Path, document: Any) -> Any:
        if path.name == boundary:
            raise RuntimeError("fixture interruption after scope binding")
        return original(layout, path, document)

    monkeypatch.setattr(module, "write_document", interrupted)
    with pytest.raises(RuntimeError, match="fixture interruption"):
        configure(example.layout, example.configuration)
    baseline = example.layout.path("resources", "shared", "baseline.jsonl")
    inode, digest = baseline.stat().st_ino, file_digest(baseline)
    monkeypatch.setattr(module, "write_document", original)
    receipt = example.receipt(configure(example.layout, example.configuration))
    resources = ResourceManager(example.layout, receipt.scope)
    assert baseline.stat().st_ino == inode and file_digest(baseline) == digest
    assert resources.scope.previously_used_gpu_seconds == 7


def test_existing_configuration_keeps_pinned_worker_and_hashes(
    example: Example, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tasks.base.annotation.worker_decision import DECISION_PATH

    historical_decision = example.layout.repository / "historical-decision.toml"
    historical_decision.write_text(
        DECISION_PATH.read_text().replace('agent_effort = "max"', 'agent_effort = "high"')
    )
    original = example.configuration.model_copy(
        update={"plan": example.configuration.plan.model_copy(update={"agent_effort": "high"})}
    )
    # Freeze an old campaign under its former code, then resume with current code.
    with monkeypatch.context() as context:
        context.setattr(
            "src.tasks.base.annotation.worker_decision.DECISION_PATH", historical_decision
        )
        reference = configure(example.layout, original)
    receipt = example.receipt(reference)
    paths = [
        example.layout.artifact_path(ref)
        for ref in (reference, receipt.request, receipt.plan, receipt.runtime, receipt.scope)
    ]
    before = [(path.read_bytes(), file_digest(path), path.stat().st_ino) for path in paths]
    assert configure(example.layout, original) == reference
    plan = read_document(example.layout, receipt.plan, CampaignPlan)
    assert plan.agent_effort == "high"
    with pytest.raises(ValueError, match="immutable"):
        configure(example.layout, example.configuration)
    assert [(path.read_bytes(), file_digest(path), path.stat().st_ino) for path in paths] == before


@pytest.mark.parametrize("damage", ["limits", "missing_reference"])
def test_reuse_never_creates_a_replacement_budget(
    example: Example, damage: str
) -> None:
    first = example.receipt(configure(example.layout, example.configuration))
    plan = example.configuration.plan.model_copy(update={"campaign_id": "next"})
    reference = first.scope
    if damage == "limits":
        plan = plan.model_copy(
            update={
                "resources": plan.resources.model_copy(
                    update={"gpu_seconds": plan.resources.gpu_seconds + 1}
                )
            }
        )
    else:
        reference = reference.model_copy(
            update={"path": "resources/missing/scope.json"}
        )
    changed = example.configuration.model_copy(
        update={"plan": plan, "budget": ExistingBudget(scope=reference)}
    )
    with pytest.raises((ValueError, FileNotFoundError)):
        configure(example.layout, changed)
    assert len(list(example.layout.path("resources").glob("*/baseline.jsonl"))) == 1
    assert not example.layout.path("campaigns", "next").exists()


def test_explicit_code_update_keeps_plan_runtime_inputs_and_budget(
    example: Example, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tasks.annotation.code_update import CodeUpdateReceipt, update_code
    from src.tasks.base.annotation.reproducibility import (
        CodeRevision,
        require_frozen_code,
    )

    layout = example.layout
    configured = example.receipt(configure(layout, example.configuration))
    runtime = read_document(layout, configured.runtime, Runtime)
    controller = Controller(layout, runtime)
    original_plan = layout.artifact_path(configured.plan).read_bytes()
    original_runtime = layout.artifact_path(configured.runtime).read_bytes()
    original_scope = controller.resources.scope
    identity = ("c" * 40, hashlib.sha256(b"").hexdigest())
    monkeypatch.setattr(
        "src.tasks.annotation.code_update.checkout_identity", lambda _: identity
    )
    monkeypatch.setattr(
        "src.tasks.base.annotation.reproducibility.checkout_identity",
        lambda _: identity,
    )
    reference = update_code(
        controller,
        configured.runtime,
        example.blob,
        reason="synthetic verified bug fix",
    )
    assert (
        update_code(
            controller,
            configured.runtime,
            example.blob,
            reason="synthetic verified bug fix",
        )
        == reference
    )
    receipt = read_document(layout, reference, CodeUpdateReceipt)
    updated = read_document(layout, receipt.runtime, Runtime)
    revision = read_document(layout, receipt.revision, CodeRevision)
    assert updated == runtime.model_copy(update={"code_revision": receipt.revision})
    assert (
        revision.plan,
        revision.scope,
        revision.previous_runtime,
        revision.verification,
    ) == (configured.plan, configured.scope, configured.runtime, example.blob)
    assert layout.artifact_path(configured.plan).read_bytes() == original_plan
    assert layout.artifact_path(configured.runtime).read_bytes() == original_runtime
    assert b'"code_revision"' not in original_runtime
    assert controller.resources.scope == original_scope
    require_frozen_code(
        PROJECT_ROOT,
        controller.plan,
        layout=layout,
        revision=receipt.revision,
        scope=runtime.scope,
    )
    with pytest.raises(ValueError, match="frozen commit/diff"):
        require_frozen_code(PROJECT_ROOT, controller.plan)
    with pytest.raises(ValueError, match="another plan or resource scope"):
        require_frozen_code(
            PROJECT_ROOT,
            controller.plan,
            layout=layout,
            revision=receipt.revision,
            scope=example.blob,
        )
    layout.artifact_path(example.blob).write_bytes(b"changed verification evidence")
    with pytest.raises(ValueError, match="size changed|hash changed"):
        require_frozen_code(
            PROJECT_ROOT,
            controller.plan,
            layout=layout,
            revision=receipt.revision,
            scope=runtime.scope,
        )


def test_code_update_keeps_single_request_cost_and_reserves_whole_new_session(
    example: Example, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tasks.annotation.code_update import CodeUpdateReceipt, update_code
    from src.tasks.annotation.contracts import OperationInput, ServiceSessionOperation
    from src.tasks.base.annotation.execution.contracts import StageLaunch

    layout = example.layout
    configured = example.receipt(configure(layout, example.configuration))
    runtime = read_document(layout, configured.runtime, Runtime)
    controller = Controller(layout, runtime)
    monkeypatch.setattr(
        "src.tasks.annotation.code_update.checkout_identity",
        lambda _: ("c" * 40, hashlib.sha256(b"").hexdigest()),
    )
    monkeypatch.setattr(
        "src.tasks.base.annotation.reproducibility.checkout_identity",
        lambda _: ("c" * 40, hashlib.sha256(b"").hexdigest()),
    )
    revision = read_document(
        layout,
        update_code(
            controller, configured.runtime, example.blob, reason="synthetic update"
        ),
        CodeUpdateReceipt,
    )
    updated = Controller(layout, read_document(layout, revision.runtime, Runtime))
    assert updated.runtime.costs == runtime.costs
    launches: list[StageLaunch] = []

    def capture(launch: StageLaunch) -> dict[str, object]:
        launches.append(launch)
        return {"state": "pending"}

    monkeypatch.setattr(updated.stages, "submit", capture)
    updated.operation(
        OperationInput(
            plan=runtime.plan,
            operation=ServiceSessionOperation(
                session=1,
                maximum_requests=128,
                maximum_services_per_attempt=512,
                duration_seconds=3,
            ),
        )
    )
    assert (
        launches[0].resource.storage_bytes == runtime.cost("render").storage_bytes * 128
    )
    assert launches[0].code_revision == revision.revision


@pytest.mark.parametrize("service_session", [False, True])
def test_code_update_reads_old_attempt_without_launching_or_changing_its_cost(
    example: Example, monkeypatch: pytest.MonkeyPatch, service_session: bool
) -> None:
    from src.tasks.annotation.code_update import CodeUpdateReceipt, update_code
    from src.tasks.annotation.contracts import (
        OperationInput,
        ScreenOperation,
        ServiceSessionOperation,
    )
    from src.tasks.base.annotation.execution.contracts import StageLaunch
    from src.tasks.base.annotation.execution.runner import stage_directory

    layout = example.layout
    configured = example.receipt(configure(layout, example.configuration))
    runtime = read_document(layout, configured.runtime, Runtime)
    controller = Controller(layout, runtime)
    identity = ("c" * 40, hashlib.sha256(b"").hexdigest())
    monkeypatch.setattr(
        "src.tasks.annotation.code_update.checkout_identity", lambda _: identity
    )
    monkeypatch.setattr(
        "src.tasks.base.annotation.reproducibility.checkout_identity",
        lambda _: identity,
    )
    revision = read_document(
        layout,
        update_code(
            controller, configured.runtime, example.blob, reason="synthetic update"
        ),
        CodeUpdateReceipt,
    )
    operation = OperationInput(
        plan=runtime.plan,
        operation=ServiceSessionOperation(
            session=1,
            maximum_requests=128,
            maximum_services_per_attempt=512,
            duration_seconds=3,
        )
        if service_session
        else ScreenOperation(source_id="a" * 64),
    )

    def record_pending(launch: StageLaunch) -> dict[str, object]:
        # Reproduce a launch written by the pre-fix code with a one-request cost.
        launch = launch.model_copy(
            update={
                "resource": launch.resource.model_copy(
                    update={
                        "storage_bytes": runtime.cost(operation.stage).storage_bytes
                    }
                )
            }
        )
        ref = write_document(
            layout, stage_directory(layout, launch) / "launch.json", launch
        )
        return {"state": "pending", "launch": ref.model_dump()}

    monkeypatch.setattr(controller.stages, "submit", record_pending)
    first = controller.operation(operation)
    old_ref = ArtifactRef.model_validate(first["launch"])
    original = layout.artifact_path(old_ref).read_bytes()
    updated = Controller(layout, read_document(layout, revision.runtime, Runtime))
    monkeypatch.setattr(updated.stages, "status", lambda _: first)
    monkeypatch.setattr(
        updated.stages, "submit", lambda _: pytest.fail("old code must not relaunch")
    )
    assert updated.operation(operation) == first
    assert layout.artifact_path(old_ref).read_bytes() == original
    updated.jobs.runtime = updated.runtime.model_copy(
        update={
            "costs": tuple(
                cost.model_copy(update={"storage_bytes": cost.storage_bytes + 1})
                for cost in runtime.costs
            )
        }
    )
    with pytest.raises(ValueError, match="resource/command configuration changed"):
        updated.operation(operation)


def test_explicit_pending_cancellation_preserves_request_and_recovers_receipt(
    example: Example, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tasks.annotation import recovery
    from src.tasks.annotation.contracts import CancelPendingStage, RecoveryInput
    from src.tasks.base.annotation.execution.contracts import StageLaunch
    from src.tasks.base.annotation.resources import ResourceRequest

    configured = example.receipt(configure(example.layout, example.configuration))
    controller = Controller(
        example.layout, read_document(example.layout, configured.runtime, Runtime)
    )
    request = ResourceRequest(
        request_id="cancel-pending",
        plan=configured.plan,
        stage="acquire",
        pss_bytes=1024,
        storage_bytes=1024,
        gpu_seconds=0.0,
    )
    controller.resources.submit(request)
    launch = write_document(
        example.layout,
        example.layout.path("campaigns", "fixture", "pending-launch.json"),
        StageLaunch(
            scope=configured.scope,
            resource=request,
            command=("fixture-command-never-executed",),
            code_root=str(PROJECT_ROOT),
            timeout_seconds=10.0,
        ),
    )
    data = RecoveryInput(
        plan=configured.plan,
        reason="old code attempt replaced after a verified fix",
        operation=CancelPendingStage(launch=launch),
    )
    original = recovery.write_document

    def interrupt(layout: Any, path: Path, document: Any) -> Any:
        if path.name == "result.json":
            raise RuntimeError("fixture interruption after cancellation")
        return original(layout, path, document)

    monkeypatch.setattr(recovery, "write_document", interrupt)
    with pytest.raises(RuntimeError, match="fixture interruption"):
        recovery.recover(controller, data)
    monkeypatch.setattr(recovery, "write_document", original)
    ref = recovery.recover(controller, data)
    assert recovery.recover(controller, data) == ref
    row = controller.resources._row(request)
    assert row["state"] == "cancelled" and row["reason"] == data.reason
    assert row["request"] == request.canonical_bytes().decode()
