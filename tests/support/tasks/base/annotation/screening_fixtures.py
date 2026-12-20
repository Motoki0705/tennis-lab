from __future__ import annotations

import sys
from pathlib import Path

import pytest

from src.tasks.annotation.contracts import (
    OperationInput,
    OperationReceipt,
    PredictOperation,
    PrepareOperation,
    ScreenOperation,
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
)
from src.tasks.base.annotation.contracts import ArtifactRef, ClipManifest
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import save_plan
from src.tasks.base.annotation.predictions import (
    PredictionContext,
    Predictions,
)
from src.tasks.base.annotation.storage import StorageCatalog
from src.tasks.base.annotation.workers.contracts import WorkOutcome, WorkRequest
from src.utils.paths import PROJECT_ROOT
from tests.support.tasks.annotation import record_stage
from tests.support.tasks.annotation_resources import (
    no_hardware_telemetry as no_hardware_telemetry,
)
from tests.support.tasks.screening import (
    Example,
)
from tests.support.tasks.screening import example as example


def excluded_worker(example: Example, selection: ArtifactRef, state: str) -> None:
    from src.tasks.base.annotation.storage.contracts import Protection
    from src.tasks.base.annotation.workers.contracts import (
        AttemptResult,
        ExitReceipt,
        Launch,
        PreparedWorker,
    )
    from src.tasks.base.annotation.workers.ledger import WorkerLedger

    layout, plan = example.layout, example.screening.plan
    request = WorkRequest(adapter="source_screening", adapter_version="v1", stage="screen",
                          subject_id=example.source.source_id, payload=example.request.prepared_input, inputs=())
    directory = layout.path("campaigns", "fixture", "fixture-attempt")
    launch = write_document(layout, directory / "launch.json", Launch(
        work_id=request.work_id,
        attempt="fixture-attempt",
        plan=annotation_reference(layout, save_plan(layout, plan)),
        request=request,
        prepared=PreparedWorker(prompt=write_asset(layout, directory / "prompt.txt", b"fixture")),
        directory=str(directory),
        code_root=str(PROJECT_ROOT),
        codex_binary="codex",
        codex_home=str(layout.repository / ".codex-fixture"),
        timeout_seconds=10,
        test_command=(sys.executable, "-c", "pass"),
        test_root=str(layout.repository),
    ))
    execution = write_document(layout, directory / "exit.json", ExitReceipt(
        launch_digest=launch.digest,
        exit_code=0,
        status="succeeded",
        started_at="2026-01-01T00:00:00Z",
        ended_at="2026-01-01T00:00:00Z",
        elapsed_seconds=0,
        events=write_asset(layout, directory / "events.jsonl", b""),
        errors=write_asset(layout, directory / "stderr.log", b""),
        thread_id=None,
        reason=None,
    ))
    result = write_document(layout, layout.path("campaigns", "fixture", "worker-result.json"), AttemptResult(
        launch=launch, exit=execution, result=selection, telemetry=None,
        outcome=WorkOutcome(status="not_applicable", receipt=selection, reason="no play"),
    ))
    ledger = WorkerLedger(layout)
    with ledger.registry.transaction() as db:
        db.execute(
            "INSERT INTO worker_tasks VALUES (?,?,?,?,?,?,?,NULL)",
            (
                request.work_id,
                plan.campaign_id,
                plan.sha256,
                request.canonical_bytes().decode(),
                state,
                "fixture-attempt",
                result.canonical_bytes().decode(),
            ),
        )
    StorageCatalog(layout).protect(
        Protection(
            protection_id="worker-inputs-v1-" + request.sha256,
            kind="active",
            reason="fixture screening inputs",
            references=(
                example.request.source.media,
                example.request.prepared_input,
                example.request.overview,
            ),
        )
    )


class SyntheticPredictionAdapter:
    task = "ball"

    def produce(
        self,
        layout: AnnotationLayout,
        context: PredictionContext,
        manifest: ClipManifest,
        directory: Path,
    ) -> ArtifactRef:
        return write_asset(
            layout, directory / "prediction.json", b"synthetic prediction"
        )

    def validate(
        self,
        layout: AnnotationLayout,
        context: PredictionContext,
        manifest: ClipManifest,
        result: ArtifactRef,
    ) -> None:
        assert layout.artifact_path(result).read_bytes() == b"synthetic prediction"


def finish_preview(controller: Controller, example: Example) -> None:
    """Finish synthetic selection and prediction, retaining real receipt validation."""
    example.finish()
    prepared = controller.collection.prepare(example.source.source_id)
    for operation, result in (
        (
            ScreenOperation(source_id=example.source.source_id),
            example.request.prepared_input,
        ),
        (PrepareOperation(source_id=example.source.source_id), prepared),
    ):
        record_stage(
            controller,
            OperationInput(plan=controller.runtime.plan, operation=operation),
            results=(result,),
            exited=True,
        )
    clips = read_document(example.layout, prepared, PreparationReceipt).clips
    predictions = Predictions(example.layout, controller.plan)
    results = tuple(
        predictions.run(clip, SyntheticPredictionAdapter()) for clip in clips
    )
    record_stage(
        controller,
        OperationInput(
            plan=controller.runtime.plan,
            operation=PredictOperation(task="ball", clips=clips),
        ),
        results=results,
        exited=True,
    )


def run_source_operation(
    controller: Controller, data: OperationInput, monkeypatch: pytest.MonkeyPatch
) -> OperationReceipt:
    from src.tasks.annotation.operations import execute

    reference = record_stage(controller, data)
    monkeypatch.setenv("TENNIS_ANNOTATION_STAGE_OPERATION", reference.digest)
    result = execute(controller.layout, reference)
    record_stage(controller, data, exited=True)
    receipt: OperationReceipt = read_document(controller.layout, result, OperationReceipt)
    return receipt
