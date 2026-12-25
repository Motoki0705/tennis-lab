from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import pytest

from src.tasks.annotation.contracts import (
    OperationInput,
    OperationReceipt,
    ScreenOperation,
)
from src.tasks.annotation.controller import Controller
from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    read_document,
    write_document,
)
from src.tasks.base.annotation.contracts import ArtifactRef
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.screening.contracts import (
    PreviewReceipt,
    ScreeningInput,
)
from src.tasks.base.annotation.storage import StorageCatalog
from src.tasks.base.annotation.workers.contracts import WorkOutcome, WorkRequest
from src.tasks.base.annotation.workers.services import (
    ServiceReply,
    ServiceRequest,
    request_service,
)
from tests.support.tasks.screening import (
    Example,
    controller_for,
)
from tests.support.tasks.screening import example as example


def test_parent_stage_renders_worker_images_without_treating_them_as_review(
    example: Example,
) -> None:
    controller = controller_for(example)
    layout = example.layout
    operation = OperationInput(
        plan=controller.runtime.plan,
        operation=ScreenOperation(source_id=example.source.source_id),
    )
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        state = controller.operation(operation)
        if state["state"] == "succeeded":
            break
        assert state["state"] in {"running", "draining"}, state
        time.sleep(0.02)
    assert state["state"] == "succeeded", state
    prepared = controller.receipt(state).results[0]
    request = WorkRequest(
        adapter="source_screening",
        adapter_version="v1",
        stage="screen",
        subject_id=example.source.source_id,
        payload=prepared,
        inputs=(),
    )
    # This is a synthetic worker protocol. It does not call Codex or claim image inspection.
    script = r"""
import json, pathlib, sys
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.artifacts import annotation_reference
from src.tasks.base.annotation.workers.services import ServiceRequest, request_service
layout = AnnotationLayout.testing(pathlib.Path(sys.argv[1]))
directory = pathlib.Path.cwd().parent
ref = annotation_reference(layout, directory / "request.json")
request_service(layout, directory, ServiceRequest(task_request=ref, operation="screen_preview", parameters={"start":5.0,"stop":20.0,"step":0.5}), timeout_seconds=120)
pathlib.Path("result.json").write_text('{"synthetic":true}')
print(json.dumps({"type":"thread.started","thread_id":"synthetic-only"}))
print(json.dumps({"type":"turn.completed"}))
"""
    controller.pool.test_command = (sys.executable, "-c", script, str(layout.root))
    controller.pool.start(request)
    protected = {
        ref
        for pin in StorageCatalog(layout).snapshot().protections
        for ref in pin.references
    }
    source_input = read_document(layout, prepared, ScreeningInput)
    overview = read_document(layout, source_input.overview, PreviewReceipt)
    assert source_input.source.media in protected
    assert source_input.overview in protected
    assert all(page.image in protected for page in overview.pages)
    deadline = time.monotonic() + 120
    row = controller.pool.reconcile(request)
    try:
        while row["state"] in {"running", "exited"} and time.monotonic() < deadline:
            controller._services(request, row)
            controller.broker.flush()
            time.sleep(0.02)
            row = controller.pool.reconcile(request)
        assert row["state"] == "validation_failed", row
        assert "actual identified rollout" in row["reason"]
        directory = layout.path(
            "campaigns",
            controller.plan.campaign_id,
            "workers",
            request.work_id,
            "attempt-0001",
        )
        (reply_path,) = (directory / "services").glob("*/reply.json")
        reply = read_document(
            layout, annotation_reference(layout, reply_path), ServiceReply
        )
        assert reply.status == "succeeded" and reply.result is not None
        preview = read_document(layout, reply.result, PreviewReceipt)
        assert (preview.start, preview.stop, preview.step) == (5.0, 20.0, 0.5)
        assert all(layout.artifact_path(page.image).is_file() for page in preview.pages)
        (service_path,) = (directory / "work/service-requests").glob("*.json")
        service = read_document(
            layout, annotation_reference(layout, service_path), ServiceRequest
        )
        assert (
            request_service(layout, directory, service, timeout_seconds=1)
            == reply.result
        )
        assert (
            controller.collection.ledger.source(
                controller.plan, example.source.source_id
            )["state"]
            == "acquired"
        )
    finally:
        if row["state"] in {"running", "exited"}:
            controller.pool.stop(request, reason="fixture cleanup")


@pytest.mark.parametrize("remove_old", [False, True])
def test_service_limit_survives_inbox_reordering_deletion_and_restart(
    example: Example, monkeypatch: pytest.MonkeyPatch, remove_old: bool
) -> None:
    controller = controller_for(example)
    runtime = controller.runtime.model_copy(update={"maximum_services_per_attempt": 1})
    controller = Controller(example.layout, runtime)
    request = WorkRequest(
        adapter="source_screening",
        adapter_version="v1",
        stage="screen",
        subject_id=example.source.source_id,
        payload=example.request.prepared_input,
        inputs=(),
    )
    controller.pool.test_command = (sys.executable, "-c", "import time; time.sleep(60)")
    controller.pool.start(request)
    owning_pool = controller.pool
    row = controller.pool.ledger.task(request.work_id)
    directory = example.layout.path(
        "campaigns",
        controller.plan.campaign_id,
        "workers",
        request.work_id,
        "attempt-0001",
    )
    official = annotation_reference(example.layout, directory / "request.json")
    services = sorted(
        (
            ServiceRequest(
                task_request=official,
                operation="screen_preview",
                parameters={
                    "start": float(start),
                    "stop": float(start + 15),
                    "step": 0.5,
                },
            )
            for start in range(3)
        ),
        key=lambda service: service.sha256,
        reverse=True,
    )
    submitted: list[OperationInput] = []

    def submit(data: OperationInput) -> dict[str, Any]:
        submitted.append(data)
        return {"state": "succeeded"}

    monkeypatch.setattr(Controller, "operation", lambda self, data: submit(data))
    monkeypatch.setattr(
        Controller,
        "receipt",
        lambda self, state: OperationReceipt(
            operation=example.request_ref,
            status="complete",
            results=(example.detail_ref,),
            reason=None,
        ),
    )
    # Services now dispatch through the shared broker's bound callbacks.
    monkeypatch.setattr(controller.broker, "operation", controller.operation)
    monkeypatch.setattr(controller.broker, "receipt", controller.receipt)
    try:
        for index, service in enumerate(services):
            path = directory / "work/service-requests" / (service.sha256 + ".json")
            write_document(example.layout, path, service)
            controller._services(request, row)
            controller.broker.flush()
            reply = read_document(
                example.layout,
                annotation_reference(
                    example.layout,
                    directory / "services" / service.sha256 / "reply.json",
                ),
                ServiceReply,
            )
            assert reply.status == ("succeeded" if index == 0 else "failed")
            if index:
                assert "request count" in (reply.reason or "")
            # Reprocessing the accepted request must not consume another slot.
            controller._services(request, row)
            controller.broker.flush()
            if remove_old:
                path.unlink()
            controller = Controller(example.layout, runtime)
        assert len(submitted) == 1
    finally:
        deadline = time.monotonic() + 120
        while not (directory / "owner.json").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        owning_pool.stop(request, reason="fixture cleanup")


@pytest.mark.parametrize("empty", [False, True])
def test_controller_recovers_worker_after_source_finalized_before_worker_receipt(
    example: Example, monkeypatch: pytest.MonkeyPatch, empty: bool
) -> None:
    controller = controller_for(example)
    request = WorkRequest(
        adapter="source_screening",
        adapter_version="v1",
        stage="screen",
        subject_id=example.source.source_id,
        payload=example.request.prepared_input,
        inputs=(),
    )
    controller.pool.test_command = (
        sys.executable,
        "-c",
        "import pathlib; pathlib.Path('result.json').write_text('{}'); "
        'print(\'{"type":"thread.started","thread_id":"synthetic"}\'); '
        'print(\'{"type":"turn.completed"}\')',
    )

    def finalize(*args: Any) -> WorkOutcome:
        return WorkOutcome(
            status="not_applicable" if empty else "complete",
            receipt=example.finish(decision=example.decision(empty=empty)),
            reason="no play" if empty else None,
        )

    monkeypatch.setattr(
        "src.tasks.annotation.screening.ScreeningAdapter.validate", finalize
    )
    controller.pool.start(request)
    original_write = write_document

    def interrupt(layout: AnnotationLayout, path: Path, value: Any) -> ArtifactRef:
        if path.name == "result.receipt.json":
            raise RuntimeError("controller interrupted after source finalization")
        return original_write(layout, path, value)

    with monkeypatch.context() as patch:
        patch.setattr(
            "src.tasks.base.annotation.workers.pool.write_document", interrupt
        )
        with pytest.raises(RuntimeError, match="after source finalization"):
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                controller.pool.reconcile(request)
                time.sleep(0.02)
    assert controller.collection.ledger.source(
        controller.plan, example.source.source_id
    )["state"] == ("excluded" if empty else "screened")
    assert controller.pool.ledger.task(request.work_id)["state"] in {
        "running",
        "exited",
    }
    restarted = Controller(example.layout, controller.runtime)
    # Downstream processing is outside this recovery test.
    monkeypatch.setattr(restarted, "operation", lambda data: {"state": "waiting"})
    restarted.cycle()
    assert restarted.pool.ledger.task(request.work_id)["state"] == (
        "not_applicable" if empty else "complete"
    )
    assert restarted.status()["state"] != "running"
