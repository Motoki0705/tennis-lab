from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import pytest

from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    read_document,
    write_asset,
)
from src.tasks.base.annotation.benchmarks.capture import observe
from src.tasks.base.annotation.benchmarks.contracts import (
    ConditionSpec,
    Observation,
)
from src.tasks.base.annotation.benchmarks.inputs import (
    register_inputs,
)
from src.tasks.base.annotation.contracts import (
    ArtifactRef,
)
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import (
    CampaignPlan,
)
from src.tasks.base.annotation.resources import (
    CapacityUnavailable,
    ResourceManager,
    ResourceRequest,
)
from src.tasks.base.annotation.resources.contracts import GPUUsage
from src.tasks.base.annotation.workers.contracts import (
    Launch,
    PreparedWorker,
    WorkOutcome,
    WorkRequest,
)
from src.tasks.base.annotation.workers.ledger import WorkerStopped
from src.tasks.base.annotation.workers.pool import WorkerPool
from tests.support.tasks.ball_detection.annotation import ProposalFixture
from tests.support.tasks.benchmark_isolation import Setup
from tests.support.tasks.benchmark_isolation import setup as setup


class _Worker:
    name, version = "ball_review", "v1"

    def input_references(
        self,
        layout: AnnotationLayout,
        plan: CampaignPlan,
        request: WorkRequest,
    ) -> tuple[ArtifactRef, ...]:
        return ()

    def prepare(
        self,
        layout: AnnotationLayout,
        plan: CampaignPlan,
        request: WorkRequest,
        directory: Path,
        *,
        timeout_seconds: float,
    ) -> PreparedWorker:
        del timeout_seconds
        return PreparedWorker(
            prompt=write_asset(
                layout, directory / "prompt.md", b"synthetic isolated worker"
            )
        )

    def validate(
        self,
        layout: AnnotationLayout,
        plan: CampaignPlan,
        request: WorkRequest,
        directory: Path,
        result: ArtifactRef,
        execution: Any,
        telemetry: Any,
    ) -> WorkOutcome:
        return WorkOutcome(status="complete", receipt=result)

    def telemetry_images(self, *args: Any) -> tuple:
        return ()

    def tool_evidence(self, *args: Any) -> None:
        return None

    def classify_tool(self, name: str | None, raw_input: str) -> str:
        return "fixture"


def test_same_subject_conditions_use_distinct_shared_resource_requests(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The full-suite pytest process is not part of this synthetic workload.
    # Supervisor/child ownership and their real PSS measurements remain active.
    monkeypatch.setattr(ResourceManager, "observe", lambda self, pid: None)
    monkeypatch.setattr(
        "src.tasks.base.annotation.resources.scheduler.gpu_usage",
        lambda _pids: GPUUsage(
            status="unavailable",
            owned_vram_bytes=None,
            device_vram_bytes=None,
            maximum_utilization_percent=None,
            reason="CPU fixture",
        ),
    )
    command = (
        sys.executable,
        "-c",
        'import pathlib; pathlib.Path(\'result.json\').write_text(\'{}\'); print(\'{"type":"thread.started","thread_id":"fixture"}\'); print(\'{"type":"turn.completed"}\')',
    )
    launches = []
    for number in (10, 25):
        plan, ref, local = setup.condition(number)
        register_inputs(setup.shared, ref, (ProposalFixture(),))
        request = WorkRequest(
            adapter="ball_review",
            adapter_version="v1",
            stage="review",
            subject_id=setup.env.manifest.clip_id,
            payload=setup.env.save(
                setup.env.context.model_copy(
                    update={"plan": read_document(local, ref, ConditionSpec).plan}
                )
            ),
            inputs=(setup.env.manifest_ref, setup.env.context.prediction),
        )
        pool = WorkerPool(
            local,
            plan,
            (_Worker(),),
            test_command=command,
            resources=ResourceManager(local, setup.manager.reference),
            worker_pss_bytes=16 * 1024**2,
            worker_storage_bytes=1024**2,
            timeout_seconds=120,
        )
        assert pool.start(request) is not None
        until = time.monotonic() + 120
        while time.monotonic() < until:
            state = pool.reconcile(request)
            if state["state"] not in {"running", "exited"}:
                break
            time.sleep(0.02)
        assert state["state"] == "complete", state
        _, launch = pool._launch(pool.ledger.task(request.work_id))
        launches.append(launch)
        observation = read_document(
            setup.shared, observe(setup.shared, ref), Observation
        )
        assert observation.task_states == {"complete": 1}
        assert len(observation.attempts) == 1
        assert observation.attempts[0].launch == annotation_reference(
            local, Path(launch.directory) / "launch.json"
        )
    assert launches[0].work_id == launches[1].work_id
    assert launches[0].resource_request is not None
    assert launches[1].resource_request is not None
    assert (
        launches[0].resource_request.request_id
        != launches[1].resource_request.request_id
    )
    with setup.manager.registry.transaction() as db:
        assert db.execute("SELECT count(*) FROM resource_requests").fetchone()[0] == 2
    assert setup.manager.scope.previously_used_gpu_seconds == 7.0


@pytest.mark.parametrize("interrupted_after_admission", [False, True])
def test_benchmark_worker_recovers_unregistered_resource_request(
    setup: Setup,
    monkeypatch: pytest.MonkeyPatch,
    interrupted_after_admission: bool,
) -> None:
    monkeypatch.setattr(ResourceManager, "observe", lambda self, pid: None)
    monkeypatch.setattr(
        "src.tasks.base.annotation.resources.scheduler.gpu_usage",
        lambda _pids: GPUUsage(
            status="unavailable",
            owned_vram_bytes=None,
            device_vram_bytes=None,
            maximum_utilization_percent=None,
            reason="CPU fixture",
        ),
    )
    plan, ref, local = setup.condition(10)
    register_inputs(setup.shared, ref, (ProposalFixture(),))
    request = WorkRequest(
        adapter="ball_review",
        adapter_version="v1",
        stage="review",
        subject_id=setup.env.manifest.clip_id,
        payload=setup.env.save(
            setup.env.context.model_copy(
                update={"plan": read_document(local, ref, ConditionSpec).plan}
            )
        ),
        inputs=(setup.env.manifest_ref, setup.env.context.prediction),
    )

    def reopen() -> WorkerPool:
        return WorkerPool(
            local,
            plan,
            (_Worker(),),
            test_command=(
                sys.executable,
                "-c",
                'import pathlib; pathlib.Path("result.json").write_text("{}"); '
                'print(\'{"type":"thread.started","thread_id":"fixture"}\'); '
                'print(\'{"type":"turn.completed"}\')',
            ),
            resources=ResourceManager(local, setup.manager.reference),
            worker_pss_bytes=16 * 1024**2,
            worker_storage_bytes=1024**2,
            timeout_seconds=120,
        )

    pool = reopen()
    resources = pool.resources
    assert resources is not None
    admit = resources._admit

    def deny_or_interrupt(resource_request: ResourceRequest) -> None:
        if interrupted_after_admission:
            admit(resource_request)
            raise RuntimeError("dispatcher interrupted after resource admission")
        raise CapacityUnavailable("fixture capacity is temporarily full")

    with monkeypatch.context() as patch:
        patch.setattr(resources, "_admit", deny_or_interrupt)
        with pytest.raises(
            RuntimeError if interrupted_after_admission else CapacityUnavailable,
            match="dispatcher interrupted|temporarily full",
        ):
            pool.start(request)
    assert not pool.children
    assert pool.ledger.task(request.work_id)["state"] == "ready"
    with pool.ledger.registry.transaction() as db:
        assert db.execute("SELECT count(*) FROM worker_attempts").fetchone()[0] == 0
        assert (
            db.execute(
                "SELECT name FROM sqlite_master WHERE name='resource_requests'"
            ).fetchone()
            is None
        )
    path = local.path(
        "campaigns",
        plan.campaign_id,
        "workers",
        request.work_id,
        "attempt-0001",
        "launch.json",
    )
    original_launch = annotation_reference(local, path)
    launch = read_document(local, original_launch, Launch)
    assert launch.resource_request is not None
    with resources.registry.transaction() as db:
        row = db.execute("SELECT id,state FROM resource_requests").fetchone()
        assert row["id"] == resources.key(launch.resource_request)
        assert row["state"] == ("running" if interrupted_after_admission else "pending")

    resumed = reopen()
    if interrupted_after_admission:
        with pytest.raises(WorkerStopped, match="explicit retry"):
            resumed.start(request)
    attempt = resumed.start(request, retry=interrupted_after_admission)
    assert attempt == request.work_id + (
        "-0002" if interrupted_after_admission else "-0001"
    )
    until = time.monotonic() + 120
    while time.monotonic() < until:
        state = resumed.reconcile(request)
        if state["state"] not in {"running", "exited"}:
            break
        time.sleep(0.02)
    assert state["state"] == "complete", state
    assert annotation_reference(local, path) == original_launch
    with resumed.ledger.registry.transaction() as db:
        attempts = db.execute(
            "SELECT number,state FROM worker_attempts ORDER BY number"
        ).fetchall()
    assert [tuple(row) for row in attempts] == (
        [(1, "failed"), (2, "complete")]
        if interrupted_after_admission
        else [(1, "complete")]
    )
    rows = setup.manager.status()["requests"]
    assert sorted(row["state"] for row in rows) == (
        ["abandoned", "complete"] if interrupted_after_admission else ["complete"]
    )
