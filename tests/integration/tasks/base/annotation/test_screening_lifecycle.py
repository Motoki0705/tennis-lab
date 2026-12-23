from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest

from src.tasks.annotation.contracts import (
    AcquireOperation,
    OperationInput,
    OperationReceipt,
    PrepareOperation,
    RestoreSourceOperation,
)
from src.tasks.annotation.controller import Controller
from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    read_document,
    write_asset,
    write_document,
)
from src.tasks.base.annotation.collection.contracts import (
    PreparationReceipt,
    SelectionReceipt,
)
from src.tasks.base.annotation.contracts import ArtifactRef, ClipManifest
from src.tasks.base.annotation.execution.contracts import (
    StageLaunch,
)
from src.tasks.base.annotation.media import encode_video
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.resources import (
    BudgetStopped,
    CapacityUnavailable,
)
from src.tasks.base.annotation.resources.contracts import GPUUsage
from src.tasks.base.annotation.screening.contracts import (
    PreviewReceipt,
    ScreeningRequest,
)
from src.tasks.base.annotation.screening.images import make_sheets
from src.tasks.base.annotation.screening.service import (
    attempt_directory,
    request_preview,
)
from src.tasks.base.annotation.workers.contracts import WorkOutcome, WorkRequest
from src.tasks.base.annotation.workers.services import (
    ServiceReply,
    ServiceRequest,
)
from src.utils.paths import PROJECT_ROOT
from tests.support.tasks.annotation import record_stage, record_stage_exit
from tests.support.tasks.annotation_resources import (
    no_hardware_telemetry as no_hardware_telemetry,
)
from tests.support.tasks.base.annotation.screening_fixtures import (
    excluded_worker,
    finish_preview,
    run_source_operation,
)
from tests.support.tasks.screening import (
    Example,
    controller_for,
    create_controller,
    make_example,
    setup,
)
from tests.support.tasks.screening import example as example


@pytest.mark.parametrize("stop_at", ["budget", "quota_status"])
def test_controller_stop_cancels_pending_screening(
    example: Example, monkeypatch: pytest.MonkeyPatch, stop_at: str
) -> None:
    monkeypatch.setattr(
        "src.tasks.base.annotation.resources.scheduler.gpu_usage",
        lambda _pids: GPUUsage(
            status="unavailable",
            owned_vram_bytes=None,
            device_vram_bytes=None,
            maximum_utilization_percent=None,
            reason="CPU-only screening fixture",
        ),
    )
    controller = controller_for(example)
    pool = controller.pool
    pool.test_command = (sys.executable, "-c", "raise AssertionError('unexpected launch')")
    pool.worker_pss_bytes = controller.plan.resources.total_pss_bytes + 1
    request = WorkRequest(
        adapter="source_screening",
        adapter_version="v1",
        stage="screen",
        subject_id=example.source.source_id,
        payload=example.request.prepared_input,
        inputs=(),
    )
    with pytest.raises(CapacityUnavailable, match="PSS reservations"):
        pool.start(request)
    assert pool.ledger.task(request.work_id)["state"] == "ready"
    assert controller.resources.status()["requests"][0]["state"] == "pending"
    reason = "fixture screening stop"
    if stop_at == "budget":
        with controller.resources.registry.transaction() as db:
            db.execute("UPDATE resource_scopes SET stop_reason=?", (reason,))
        assert controller.resources.sample().stopped_reason == reason
        with pytest.raises(BudgetStopped, match=reason):
            controller.cycle()
    else:
        pool.ledger.stop_campaign(controller.plan.campaign_id, reason)
        assert controller.status()["state"] == "blocked"
    cancelled = controller.resources.status()["requests"][0]
    assert (cancelled["state"], cancelled["reason"]) == ("cancelled", reason)
    assert pool.ledger.task(request.work_id)["state"] == "cancelled"
    assert not pool.children


def test_real_timeline_selection_and_resume(
    example: Example, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert len(example.detail.pages) == 2
    samples = [sample for page in example.detail.pages for sample in page.samples]
    assert [sample.seconds for sample in samples] == [index / 2 for index in range(30)]
    assert (
        example.screening.request(
            example.request.prepared_input,
            attempt_directory(example.layout, example.request),
        )
        == example.request_ref
    )
    with monkeypatch.context() as patch:
        patch.setattr(
            example.screening.collection,
            "select",
            lambda _: (_ for _ in ()).throw(RuntimeError("ledger gap")),
        )
        with pytest.raises(RuntimeError, match="ledger gap"):
            example.finish()
    receipt = example.finish()
    assert example.finish() == receipt
    selection = read_document(example.layout, receipt, SelectionReceipt)
    assert len(selection.windows) == 1
    assert (selection.windows[0].start, selection.windows[0].stop) == (0.0, 15.0)
    assert (selection.windows[0].target_start, selection.windows[0].target_stop) == (
        1.0,
        14.0,
    )
    assert selection.shortage_reason == "only one fixture window qualifies"
    assert (
        example.screening.collection.ledger.source(
            example.screening.plan, example.source.source_id
        )["state"]
        == "screened"
    )
    prepared = example.screening.collection.prepare(example.source.source_id)
    assert prepared.size_bytes > 0


@pytest.mark.parametrize("excluded", [False, True])
@pytest.mark.parametrize("invalid", [None, "missing_intent", "retained_evidence"])
def test_acquisition_receipt_validates_retired_source_evidence(
    tmp_path: Path, excluded: bool, invalid: str | None
) -> None:
    sample = make_example(*setup(tmp_path, jpeg=True))
    controller = controller_for(sample)
    layout, collection = sample.layout, sample.screening.collection
    acquisition = ArtifactRef.model_validate_json(
        collection.ledger.source(collection.plan, sample.source.source_id)["acquisition"]
    )
    operation = record_stage(
        controller,
        OperationInput(
            plan=controller.runtime.plan,
            operation=AcquireOperation(source_id=sample.source.source_id),
        ),
        results=(acquisition,), exited=True,
    )
    state = controller.stages.status(annotation_reference(
        layout, layout.artifact_path(operation).parent / "launch.json"
    ))
    assert controller.receipt(state).results == (acquisition,)
    selection = sample.finish(decision=sample.decision(empty=excluded))
    if excluded:
        excluded_worker(sample, selection, "not_applicable")
        collection.retire_excluded(sample.source.source_id)
        retained = selection
    else:
        prepared = collection.prepare(sample.source.source_id)
        clip = read_document(layout, prepared, PreparationReceipt).clips[0]
        retained = read_document(layout, clip, ClipManifest).media
    assert not layout.artifact_path(sample.request.source.media).exists()
    if invalid == "missing_intent":
        layout.path(
            "sources", sample.source.source_id,
            collection.plan.preparation.digest, "retirement-intent.json",
        ).unlink()
    elif invalid == "retained_evidence":
        layout.artifact_path(retained).write_bytes(b"tampered retained evidence")
    if invalid is None:
        assert Controller(layout, controller.runtime).receipt(state).results == (acquisition,)
    else:
        with pytest.raises((ValueError, OSError)):
            Controller(layout, controller.runtime).receipt(state)


def test_preview_atomic_publish_cache_and_invalid_interval(
    example: Example, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(
            "src.tasks.base.annotation.screening.images.os.rename",
            lambda *_: (_ for _ in ()).throw(OSError("interrupted")),
        )
        with pytest.raises(OSError, match="interrupted"):
            request_preview(
                example.layout, example.request, start=16.0, stop=31.0, step=0.5
            )
    directory = attempt_directory(example.layout, example.request) / "previews"
    # The source overview is shared outside the worker; only the first detail is here.
    assert len(list(directory.iterdir())) == 1
    ref = request_preview(
        example.layout, example.request, start=16.0, stop=31.0, step=0.5
    )
    monkeypatch.setattr(
        "src.tasks.base.annotation.screening.images.av.open",
        lambda *_: pytest.fail("cache must not decode"),
    )
    assert (
        request_preview(
            example.layout, example.request, start=16.0, stop=31.0, step=0.5
        )
        == ref
    )
    with pytest.raises(ValueError, match="beyond"):
        request_preview(
            example.layout, example.request, start=30.0, stop=40.0, step=0.5
        )
    with pytest.raises(ValueError, match="invalid"):
        make_sheets(
            example.layout,
            example.request.source.media,
            directory,
            origin_pts=0,
            time_base="1/10",
            start=0.0,
            stop=15.0,
            step=0.0,
        )
    example.layout.artifact_path(example.request.source.media).write_bytes(b"changed")
    with pytest.raises(ValueError, match="size changed"):
        request_preview(
            example.layout, example.request, start=16.0, stop=31.0, step=0.5
        )


def test_worker_image_service_rejects_other_attempt_and_excessive_sampling(
    example: Example,
) -> None:
    from src.tasks.annotation.operations import preview_input

    layout = example.layout
    directory = attempt_directory(layout, example.request)
    request = ServiceRequest(
        task_request=example.request_ref,
        operation="screen_preview",
        parameters={"start": 0.0, "stop": 15.0, "step": 0.001},
    )
    path = directory / "work/service-requests" / (request.sha256 + ".json")
    ref = write_document(layout, path, request)
    with pytest.raises(ValueError, match="sampling bounds"):
        preview_input(layout, ref)
    moved = write_document(
        layout, directory / "work" / (request.sha256 + ".json"), request
    )
    with pytest.raises(ValueError, match="binding"):
        preview_input(layout, moved)


@pytest.mark.parametrize(
    "reply_status,decision_status,empty,expected",
    [
        (None, "insufficient", False, "deferred"),
        ("failed", "insufficient", False, "deferred"),
        ("succeeded", "deferred", False, "deferred"),
        (None, "insufficient", True, "deferred"),
        ("succeeded", "insufficient", False, "complete"),
    ],
)
def test_technical_screening_incompletion_does_not_seal_or_exclude_source(
    example: Example,
    monkeypatch: pytest.MonkeyPatch,
    reply_status: str | None,
    decision_status: str,
    empty: bool,
    expected: str,
) -> None:
    from src.tasks.annotation.screening import ScreeningAdapter
    from src.tasks.base.annotation.workers.contracts import ExitReceipt

    layout = example.layout
    directory = attempt_directory(layout, example.request)
    service = ServiceRequest(
        task_request=example.request_ref,
        operation="screen_preview",
        parameters={"start": 0.0, "stop": 15.0, "step": 0.5},
    )
    write_document(
        layout, directory / "work/service-requests" / f"{service.sha256}.json", service
    )
    if reply_status is not None:
        write_document(
            layout,
            directory / "services" / service.sha256 / "reply.json",
            ServiceReply(
                request_digest=service.sha256,
                status="succeeded" if reply_status == "succeeded" else "failed",
                result=example.detail_ref if reply_status == "succeeded" else None,
                reason=None
                if reply_status == "succeeded"
                else "fixture render failure",
            ),
        )
    result = write_document(
        layout,
        directory / "work/result.json",
        example.decision(empty=empty).model_copy(update={"status": decision_status}),
    )
    events = write_asset(
        layout, directory / "fixture-events.txt", b"SYNTHETIC TEST ONLY"
    )
    overview = read_document(layout, example.request.overview, PreviewReceipt)
    shown = tuple(
        page.image for preview in (overview, example.detail) for page in preview.pages
    )
    monkeypatch.setattr(
        "src.tasks.annotation.screening.presented_images", lambda *_: shown
    )
    outcome = ScreeningAdapter().validate(
        layout,
        example.screening.plan,
        WorkRequest(
            adapter="source_screening",
            adapter_version="v1",
            stage="screen",
            subject_id=example.source.source_id,
            payload=example.request.prepared_input,
            inputs=(),
        ),
        directory,
        result,
        ExitReceipt(
            launch_digest="a" * 64,
            exit_code=0,
            status="succeeded",
            started_at="2026-01-01T00:00:00Z",
            ended_at="2026-01-01T00:00:01Z",
            elapsed_seconds=1.0,
            events=events,
            errors=events,
            thread_id="synthetic",
            reason=None,
        ),
        events,
    )
    assert outcome.status == expected
    row = example.screening.collection.ledger.source(
        example.screening.plan, example.source.source_id
    )
    if expected == "deferred":
        assert row["state"] == "acquired" and row["selection"] is None
        assert not (directory / "selection.json").exists()
        assert outcome.receipt == result
        assert "technically incomplete" in (outcome.reason or "")
    else:
        assert row["state"] == "screened"
        assert (
            len(read_document(layout, outcome.receipt, SelectionReceipt).windows) == 1
        )
    assert layout.artifact_path(example.request.source.media).is_file()


def test_deferred_decision_cannot_bypass_adapter_and_finalize(example: Example) -> None:
    decision = example.decision().model_copy(update={"status": "deferred"})
    with pytest.raises(ValueError, match="technically incomplete"):
        example.finish(decision=decision)
    row = example.screening.collection.ledger.source(
        example.screening.plan, example.source.source_id
    )
    assert row["state"] == "acquired" and row["selection"] is None


def sealed_screening_attempt(
    example: Example,
) -> tuple[Controller, WorkRequest, ArtifactRef, Path]:
    """Synthetic old-code completion with real selection/launch/exit artifacts."""
    from src.tasks.annotation.screening import ScreeningAdapter
    from src.tasks.base.annotation.workers.contracts import (
        AttemptResult,
        ExitReceipt,
        Launch,
    )

    controller = controller_for(example)
    layout, plan = example.layout, example.screening.plan
    request = WorkRequest(
        adapter="source_screening",
        adapter_version="v1",
        stage="screen",
        subject_id=example.source.source_id,
        payload=example.request.prepared_input,
        inputs=(),
    )
    controller.pool.register(request)
    directory = layout.path(
        "campaigns", plan.campaign_id, "workers", request.work_id, "attempt-0001"
    )
    prepared = ScreeningAdapter().prepare(
        layout, plan, request, directory, timeout_seconds=60.0
    )
    task_ref = annotation_reference(layout, directory / "request.json")
    body = read_document(layout, task_ref, ScreeningRequest)
    detail = request_preview(layout, body, start=0.0, stop=15.0, step=0.5)
    sample = Example(
        layout,
        example.screening,
        example.source,
        task_ref,
        body,
        detail,
        read_document(layout, detail, PreviewReceipt),
    )
    selection = sample.finish()
    launch = Launch(
        work_id=request.work_id,
        attempt=request.work_id + "-0001",
        plan=controller.runtime.plan,
        request=request,
        prepared=prepared,
        directory=str(directory),
        code_root=str(PROJECT_ROOT),
        codex_binary=sys.executable,
        codex_home=str(layout.path("cache", "codex")),
        timeout_seconds=20.0,
        test_command=("synthetic-no-process",),
        test_root=str(layout.root),
    )
    launch_ref = write_document(layout, directory / "launch.json", launch)
    event = write_asset(
        layout, directory / "synthetic-events.txt", b"SYNTHETIC FIXTURE ONLY"
    )
    execution = write_document(
        layout,
        directory / "exit.json",
        ExitReceipt(
            launch_digest=launch_ref.digest,
            exit_code=0,
            status="succeeded",
            started_at="2026-01-01T00:00:00Z",
            ended_at="2026-01-01T00:00:01Z",
            elapsed_seconds=1.0,
            events=event,
            errors=event,
            thread_id="synthetic",
            reason=None,
        ),
    )
    result = write_document(
        layout,
        directory / "result.receipt.json",
        AttemptResult(
            launch=launch_ref,
            exit=execution,
            result=event,
            telemetry=None,
            outcome=WorkOutcome(status="complete", receipt=selection),
        ),
    )
    with controller.pool.ledger.registry.transaction() as db:
        db.execute(
            "INSERT INTO worker_attempts VALUES (?,?,1,'complete',?,NULL)",
            (
                launch.attempt,
                request.work_id,
                launch_ref.canonical_bytes().decode(),
            ),
        )
        db.execute(
            "UPDATE worker_tasks SET state='complete',current_attempt=?,result=? WHERE id=?",
            (
                launch.attempt,
                result.canonical_bytes().decode(),
                request.work_id,
            ),
        )
    return controller, request, selection, directory


@pytest.mark.parametrize(
    "mode", ["recover_after_crash", "no_unresolved_service", "prepared_source"]
)
def test_explicit_reopen_preserves_old_evidence_and_refuses_prepared_sources(
    example: Example, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    from src.tasks.annotation import recovery as recovery_module
    from src.tasks.annotation.contracts import RecoveryInput, ReopenScreening

    controller, request, selection, directory = sealed_screening_attempt(example)
    layout = example.layout
    request_ref = write_document(layout, directory / "work-request.json", request)
    before = {
        path: path.read_bytes()
        for path in (
            layout.artifact_path(selection),
            directory / "result.receipt.json",
            directory / "launch.json",
        )
    }
    operation = RecoveryInput(
        plan=controller.runtime.plan,
        reason="synthetic old code sealed an unfinished image request",
        operation=ReopenScreening(
            request=request_ref,
            after_attempt=request.work_id + "-0001",
            selection=selection,
        ),
    )
    if mode != "no_unresolved_service":
        service = ServiceRequest(
            task_request=annotation_reference(layout, directory / "request.json"),
            operation="screen_preview",
            parameters={"start": 16.0, "stop": 31.0, "step": 0.5},
        )
        write_document(
            layout,
            directory / "work/service-requests" / f"{service.sha256}.json",
            service,
        )
    if mode == "prepared_source":
        controller.collection.prepare(example.source.source_id)
    if mode != "recover_after_crash":
        with pytest.raises(ValueError, match="unresolved image|prepared or excluded"):
            recovery_module.recover(controller, operation)
        assert controller.pool.reconcile(request)["state"] == "complete"
        return
    original = recovery_module.write_document

    def fail_after_transaction(
        layout: AnnotationLayout, path: Path, value: object
    ) -> ArtifactRef:
        if path.name == "result.json":
            raise OSError("synthetic crash after atomic invalidation")
        return original(layout, path, value)

    with monkeypatch.context() as patch:
        patch.setattr(recovery_module, "write_document", fail_after_transaction)
        with pytest.raises(OSError, match="synthetic crash"):
            recovery_module.recover(controller, operation)
    result = recovery_module.recover(controller, operation)
    assert recovery_module.recover(controller, operation) == result
    row = controller.collection.ledger.source(controller.plan, example.source.source_id)
    assert row["state"] == "acquired" and row["selection"] is None
    assert controller.pool.reconcile(request)["state"] == "validation_failed"
    assert all(path.read_bytes() == content for path, content in before.items())
    with controller.resources.registry.transaction() as db:
        assert db.execute("SELECT count(*) FROM screening_reopens").fetchone()[0] == 1


@pytest.mark.parametrize("published", ["clip", "receipt"])
def test_reopen_refuses_an_interrupted_preparation_which_can_still_resume(
    example: Example, monkeypatch: pytest.MonkeyPatch, published: str
) -> None:
    """New windows cannot replace clips already published from the old selection."""
    from src.tasks.annotation.contracts import RecoveryInput, ReopenScreening
    from src.tasks.annotation.recovery import recover
    from src.tasks.base.annotation.collection import preparation

    controller, request, selection, directory = sealed_screening_attempt(example)
    layout, collection = example.layout, controller.collection
    source_id = example.source.source_id
    service = ServiceRequest(
        task_request=annotation_reference(layout, directory / "request.json"),
        operation="screen_preview",
        parameters={"start": 16.0, "stop": 31.0, "step": 0.5},
    )
    write_document(
        layout,
        directory / "work/service-requests" / f"{service.sha256}.json",
        service,
    )

    def interrupted(*args: object) -> None:
        raise OSError("preparation interrupted")

    with monkeypatch.context() as patch:
        if published == "clip":
            patch.setattr(preparation, "write_document", interrupted)
        else:
            patch.setattr(collection.ledger, "record_preparation", interrupted)
        with pytest.raises(OSError, match="preparation interrupted"):
            collection.prepare(source_id)
    assert list(layout.path("clips").glob("*/manifest.json"))
    before = collection.ledger.source(controller.plan, source_id)
    assert before["state"] == "screened"
    with pytest.raises(ValueError, match="resume the interrupted preparation"):
        recover(
            controller,
            RecoveryInput(
                plan=controller.runtime.plan,
                reason="synthetic old code sealed an unfinished image request",
                operation=ReopenScreening(
                    request=write_document(
                        layout, directory / "work-request.json", request
                    ),
                    after_attempt=request.work_id + "-0001",
                    selection=selection,
                ),
            ),
        )
    assert collection.ledger.source(controller.plan, source_id) == before
    collection.prepare(source_id)
    after = collection.ledger.source(controller.plan, source_id)
    assert after["state"] == "prepared" and after["selection"] == before["selection"]


def test_duplicate_acquisition_survives_shared_source_retirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout, screening, source = setup(
        tmp_path, jpeg=True, acquire=False, videos_per_channel=2,
        maximum_unprepared_sources=2,
    )
    controller = create_controller(layout, screening.plan)
    original = run_source_operation(
        controller,
        OperationInput(
            plan=controller.runtime.plan,
            operation=AcquireOperation(source_id=source.source_id),
        ),
        monkeypatch,
    )
    duplicate = source.model_copy(update={"video_id": "duplicate"})
    controller.collection.register([duplicate])
    excluded = run_source_operation(
        controller,
        OperationInput(
            plan=controller.runtime.plan,
            operation=AcquireOperation(source_id=duplicate.source_id),
        ),
        monkeypatch,
    )
    from src.tasks.base.annotation.collection.contracts import AcquisitionReceipt

    acquired = read_document(layout, original.results[0], AcquisitionReceipt)
    duplicate_acquired = read_document(layout, excluded.results[0], AcquisitionReceipt)
    assert excluded.status == "not_applicable"
    assert excluded.reason == f"duplicate content of {source.source_id}"
    assert acquired.source.media == duplicate_acquired.source.media
    assert layout.artifact_path(acquired.source.media).is_file()
    finish_preview(controller, make_example(layout, screening, source))
    assert not layout.artifact_path(acquired.source.media).exists()
    restarted = Controller(layout, controller.runtime)
    status = restarted.status()
    assert status["collection"]["sources_by_state"] == {"excluded": 1, "prepared": 1}
    assert status["state"] == "preview_ready", status["failures"]
    assert not status["failures"]


@pytest.mark.parametrize(
    "invalid",
    ["missing_result", "attempt", "acquisition", "status", "reason", "downloaded", "restored_missing_media"],
)
def test_restore_operation_rejects_mismatched_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: str
) -> None:
    from src.tasks.base.annotation.collection import restoration
    from src.tasks.base.annotation.contracts import MediaFingerprint

    example = make_example(*setup(tmp_path, jpeg=True))
    controller = controller_for(example)
    layout = example.layout
    example.finish()
    controller.collection.prepare(example.source.source_id)

    def unavailable(*args):
        raise FileNotFoundError("synthetic unavailable source")

    monkeypatch.setattr(restoration, "stage_source", unavailable)
    data = OperationInput(
        plan=controller.runtime.plan,
        operation=RestoreSourceOperation(source_id=example.source.source_id, attempt="first"),
    )
    result = run_source_operation(controller, data, monkeypatch)
    directory = layout.artifact_path(result.operation).parent
    state = controller.stages.status(annotation_reference(layout, directory / "launch.json"))
    assert controller.receipt(state) == result
    if invalid in {"attempt", "acquisition", "downloaded", "restored_missing_media"}:
        inner = read_document(layout, result.results[0], restoration.RestorationReceipt)
        updates: dict[str, Any] = {
            "attempt": {"attempt": "another-attempt"},
            "acquisition": {"acquisition": controller.plan.preparation},
            "downloaded": {"downloaded": MediaFingerprint(digest="a" * 64, size_bytes=1)},
            "restored_missing_media": {"status": "restored"},
        }[invalid]
        path = layout.artifact_path(result.results[0])
        path.write_bytes(inner.model_copy(update=updates).canonical_bytes())
        result = result.model_copy(update={"results": (annotation_reference(layout, path),)})
    outer: dict[str, Any] = (
        {"results": ()} if invalid == "missing_result"
        else {"status": "complete", "reason": None} if invalid in {"status", "restored_missing_media"}
        else {"reason": "unrelated reason"} if invalid == "reason"
        else {}
    )
    (directory / "result.json").write_bytes(result.model_copy(update=outer).canonical_bytes())
    with pytest.raises((ValueError, OSError)):
        controller.receipt(state)


@pytest.mark.parametrize(
    "invalid", [None, "missing_acquisition", "wrong_source", "reason"]
)
@pytest.mark.parametrize("exclusion_stage", ["acquire", "prepare"])
def test_preview_accepts_duplicate_exclusion_with_verified_acquisition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: str | None,
    exclusion_stage: str,
) -> None:
    from src.tasks.annotation.operations import execute

    layout, screening, source = setup(tmp_path, videos_per_channel=2)
    controller = create_controller(layout, screening.plan)
    acquisition = ArtifactRef.model_validate_json(
        controller.collection.ledger.source(controller.plan, source.source_id)[
            "acquisition"
        ]
    )
    record_stage(
        controller,
        OperationInput(
            plan=controller.runtime.plan,
            operation=AcquireOperation(source_id=source.source_id),
        ),
        results=(acquisition,),
        exited=True,
    )
    finish_preview(controller, make_example(layout, screening, source))
    duplicate = source.model_copy(update={"video_id": "duplicate"})
    if exclusion_stage == "prepare":
        # Different source bytes, but identical decoded frames in the selected clip.
        media_path = layout.path("campaigns", "inputs", "overlapping-source.mp4")
        encode_video(
            media_path, width=64, height=32, time_base=Fraction(1, 10),
            rate=Fraction(10),
            frames=(
                (
                    av.VideoFrame.from_ndarray(
                        np.full((32, 64, 3), (i if i < 160 else i + 100) % 255, np.uint8),
                        format="rgb24",
                    ),
                    i, 1,
                )
                for i in range(320)
            ),
            crf=25, preset="ultrafast",
        )
        duplicate = duplicate.model_copy(
            update={"local_media": annotation_reference(layout, media_path)}
        )
    controller.collection.register([duplicate])
    if exclusion_stage == "prepare":
        duplicate_acquisition = controller.collection.acquire(duplicate.source_id)
        record_stage(
            controller,
            OperationInput(
                plan=controller.runtime.plan,
                operation=AcquireOperation(source_id=duplicate.source_id),
            ),
            results=(duplicate_acquisition,), exited=True,
        )
        make_example(layout, screening, duplicate).finish(name="duplicate")
    data = OperationInput(
        plan=controller.runtime.plan,
        operation=AcquireOperation(source_id=duplicate.source_id)
        if exclusion_stage == "acquire"
        else PrepareOperation(source_id=duplicate.source_id),
    )
    reference = record_stage(controller, data)
    monkeypatch.setenv("TENNIS_ANNOTATION_STAGE_OPERATION", reference.digest)
    receipt_ref = execute(layout, reference)
    record_stage(controller, data, exited=True)
    restarted = Controller(layout, controller.runtime)
    status = restarted.status()
    assert status["collection"]["sources_by_state"] == {"excluded": 1, "prepared": 1}
    assert status["state"] == "preview_ready"
    receipt = read_document(layout, receipt_ref, OperationReceipt)
    row = controller.collection.ledger.source(controller.plan, duplicate.source_id)
    assert receipt.status == "not_applicable"
    assert receipt.reason == row["reason"]
    if exclusion_stage == "acquire":
        assert receipt.reason == f"duplicate content of {source.source_id}"
    else:
        assert receipt.reason is not None and receipt.reason.startswith("duplicate clip content")
        assert row["preparation"] is not None
        # The excluded clip's preparation remains evidence, not completed work.
        read_document(
            layout, ArtifactRef.model_validate_json(row["preparation"]), PreparationReceipt
        )
    assert receipt.results == (ArtifactRef.model_validate_json(row["acquisition"]),)
    # Recover an already-excluded source with the same evidence in a new stage attempt.
    recovery = record_stage(controller, data, attempt=2)
    monkeypatch.setenv("TENNIS_ANNOTATION_STAGE_OPERATION", recovery.digest)
    recovered = read_document(layout, execute(layout, recovery, attempt=2), OperationReceipt)
    record_stage(controller, data, attempt=2, exited=True)
    assert (recovered.results, recovered.reason) == (receipt.results, receipt.reason)
    assert controller.collection.ledger.source(controller.plan, duplicate.source_id)["preparation"] == row["preparation"]
    assert restarted.status()["state"] == "preview_ready"
    if invalid is not None:
        # A successful supervisor cannot make mismatched exclusion evidence valid.
        forged = record_stage(controller, data, attempt=3, exited=True)
        bad_receipt = recovered.model_copy(
            update={
                "operation": forged,
                "results": ()
                if invalid == "missing_acquisition"
                else (acquisition,)
                if invalid == "wrong_source"
                else recovered.results,
                "reason": "unregistered exclusion"
                if invalid == "reason"
                else recovered.reason,
            }
        )
        write_document(
            layout, layout.artifact_path(forged).parent / "result.json", bad_receipt
        )
        blocked = restarted.status()
        assert blocked["state"] == "blocked"
        assert any(
            failure["state"] == "invalid_receipt" for failure in blocked["failures"]
        )


@pytest.mark.parametrize("failed_retry", [False, True])
def test_explicit_acquisition_retry_recovers_failed_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_retry: bool
) -> None:
    from src.tasks.annotation.operations import execute

    layout, screening, source = setup(tmp_path, acquire=False)
    controller = create_controller(layout, screening.plan)
    original = OperationInput(
        plan=controller.runtime.plan,
        operation=AcquireOperation(source_id=source.source_id),
    )
    submitted: list[StageLaunch] = []

    def submit(launch: StageLaunch) -> dict[str, Any]:
        # Execute only the local acquisition; synthesize the supervisor's exit evidence.
        assert launch.input is not None and launch.queue is None
        directory = layout.artifact_path(launch.input).parent
        launch_ref = write_document(layout, directory / "launch.json", launch)
        monkeypatch.setenv("TENNIS_ANNOTATION_STAGE_OPERATION", launch.input.digest)
        failed = False
        try:
            execute(
                layout, launch.input,
                attempt=int(launch.command[launch.command.index("--attempt") + 1]),
            )
        except RuntimeError as error:
            assert str(error) == "synthetic acquisition failure"
            failed = True
        record_stage_exit(layout, launch_ref, failed=failed)
        submitted.append(launch)
        state: dict[str, Any] = controller.stages.status(launch_ref)
        return state

    monkeypatch.setattr(controller.stages, "submit", submit)
    retry = OperationInput(
        plan=controller.runtime.plan,
        operation=AcquireOperation(source_id=source.source_id, retry=True),
    )

    def fail_acquisition(*args: Any) -> ArtifactRef:
        raise RuntimeError("synthetic acquisition failure")

    with monkeypatch.context() as patch:
        patch.setattr(
            "src.tasks.base.annotation.collection.service.acquire_source",
            fail_acquisition,
        )
        assert controller.operation(original)["state"] == "failed"
        if failed_retry:
            assert controller.operation(retry)["state"] == "failed"
    # Neither ordinary resume nor repeating the same retry directive creates an attempt.
    assert controller.operation(original)["state"] == "failed"
    if failed_retry:
        assert controller.operation(retry)["state"] == "failed"
    assert len(submitted) == (2 if failed_retry else 1)
    assert controller.status()["state"] == "blocked"
    assert (
        controller.collection.ledger.source(controller.plan, source.source_id)["state"]
        == "failed"
    )
    recovered = controller.operation(retry, attempt=3 if failed_retry else None)
    assert recovered["state"] == "succeeded"
    number = 3 if failed_retry else 2
    assert submitted[-1].resource.request_id == f"{original.logical_id}-{number}"
    assert submitted[-1].input is not None
    assert read_document(layout, submitted[-1].input, OperationInput) == retry
    restarted = Controller(layout, controller.runtime)
    assert restarted.operation(original) == recovered
    assert restarted.operation(retry) == recovered
    assert len(submitted) == number
    with pytest.raises(ValueError, match="immutable document"):
        restarted.operation(original, attempt=number)
    finish_preview(controller, make_example(layout, screening, source))
    status = restarted.status()
    assert status["state"] == "preview_ready"
    assert not status["failures"]
    assert any(stage["state"] == "failed" for stage in status["stages"])
