from __future__ import annotations

import hashlib
import os
import signal
import subprocess
from pathlib import Path
from typing import Any

import pytest

from src.tasks.annotation.contracts import (
    HistoryOperation,
    OperationInput,
    PredictOperation,
)
from src.tasks.annotation.jobs import Operations
from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    read_document,
)
from src.tasks.base.annotation.contracts import ArtifactRef
from src.tasks.base.annotation.execution.contracts import (
    QueueConfiguration,
    StageLaunch,
)
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import (
    references,
)
from src.tasks.base.annotation.resources import (
    ResourceRequest,
)
from tests.support.tasks.annotation_jobs import operations as operations


@pytest.mark.parametrize(
    ("gpu", "finish_before_return"),
    [(False, False), (False, True), (True, False)],
    ids=["cpu", "cpu-completed-before-return", "gpu"],
)
def test_unaccepted_launch_resubmits_same_attempt_after_backlog_clears(
    operations: tuple[Operations, ArtifactRef],
    monkeypatch: pytest.MonkeyPatch,
    gpu: bool,
    finish_before_return: bool,
) -> None:
    jobs, manifest = operations
    data = OperationInput(
        plan=jobs.runtime.plan,
        operation=PredictOperation(task="ball", clips=(manifest,))
        if gpu
        else HistoryOperation(manifest=manifest),
    )
    cost = jobs.runtime.cost(data.stage)
    blocker = ResourceRequest(
        request_id="blocker",
        plan=data.plan,
        stage=data.stage,
        pss_bytes=cost.pss_bytes,
        storage_bytes=cost.storage_bytes,
        gpu_seconds=cost.gpu_seconds,
    )
    jobs.resources.submit(blocker)
    queued: list[ArtifactRef] = []
    cpu_launches: list[ArtifactRef] = []
    supervisors: list[subprocess.Popen[bytes]] = []
    original_popen = subprocess.Popen

    def assert_admitted(
        layout: AnnotationLayout, reference: ArtifactRef, state: str
    ) -> None:
        launch = read_document(layout, reference, StageLaunch)
        assert jobs.resources._row(launch.resource)["state"] == state
        retained = {
            ref
            for protection in jobs.resources.storage.catalog.snapshot().protections
            for ref in protection.references
        }
        assert {reference, *references(launch)} <= retained

    def start_cpu(command: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        assert command[1:3] == ["-m", "src.tasks.base.annotation.execution"]
        reference = annotation_reference(
            jobs.layout, Path(command[command.index("--launch") + 1])
        )
        # Check admission before the child can advance running -> draining.
        assert_admitted(jobs.layout, reference, "running")
        cpu_launches.append(reference)
        process = original_popen(command, **kwargs)
        supervisors.append(process)
        if finish_before_return:
            # Force the valid schedule where the child finishes before submit returns.
            assert process.wait(timeout=120) == 0
            assert jobs.resources._row(launch.resource)["state"] == "draining"
        return process

    def enqueue(
        layout: AnnotationLayout,
        config: QueueConfiguration,
        reference: ArtifactRef,
        code: Path,
    ) -> str:
        assert_admitted(layout, reference, "pending")
        queued.append(reference)
        key = hashlib.sha256(
            ("annotation-stage:" + reference.digest).encode()
        ).hexdigest()
        registration = (
            Path(config.directory) / "control/registrations" / (key + ".receipt")
        )
        registration.parent.mkdir(parents=True)
        registration.write_text("a" * 64 + " synthetic.job\n")
        pending = Path(config.directory) / "jobs/synthetic.job"
        pending.parent.mkdir()
        pending.write_text("synthetic queue entry; never executed")
        return "synthetic.job"

    monkeypatch.setattr("src.tasks.base.annotation.execution.runner.enqueue", enqueue)
    monkeypatch.setattr(
        "src.tasks.base.annotation.execution.runner.subprocess.Popen", start_cpu
    )
    first = jobs.operation(data)
    assert first["state"] == "waiting" and "backlog" in first["reason"]
    directory = jobs.layout.path(
        "campaigns", jobs.plan.campaign_id, "jobs", data.sha256 + "-1"
    )
    launch_ref = annotation_reference(jobs.layout, directory / "launch.json")
    launch = read_document(jobs.layout, launch_ref, StageLaunch)
    with pytest.raises(ValueError, match="missing"):
        jobs.resources._row(launch.resource)
    assert queued == cpu_launches == [] and jobs.stages.children == {}
    assert jobs.operation(data)["state"] == "waiting"
    jobs.resources.cancel_pending(blocker, reason="release synthetic backlog slot")

    # Reconstruct the controller to exercise recovery from persisted launch only.
    jobs = Operations(jobs.layout, jobs.runtime, jobs.plan, jobs.resources)
    try:
        resumed = jobs.operation(data)
        assert resumed["state"] == ("queued" if gpu else "running"), resumed
        assert ArtifactRef.model_validate(resumed["launch"]) == launch_ref
        if gpu:
            assert jobs.resources._row(launch.resource)["state"] == "pending"
        else:
            assert len(supervisors) == 1
            assert supervisors[0].wait(timeout=120) == 0
            resumed = jobs.operation(data)
            assert resumed["state"] == "succeeded", resumed
            assert jobs.receipt(resumed).status == "complete"
        assert jobs.operation(data) == resumed
        assert queued == ([launch_ref] if gpu else [])
        assert cpu_launches == ([] if gpu else [launch_ref])
        assert list(directory.parent.glob(data.sha256 + "-*")) == [directory]
    finally:
        for process in supervisors:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
