from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from src.tasks.annotation.contracts import (
    OperationInput,
    ScreenOperation,
)
from src.tasks.annotation.controller import Controller
from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    read_document,
    write_document,
)
from src.tasks.base.annotation.collection.service import Collection
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import CampaignPlan
from src.tasks.base.annotation.screening.contracts import (
    PreviewReceipt,
    ScreeningRequest,
)
from src.tasks.base.annotation.screening.service import (
    Screening,
    request_preview,
)
from src.tasks.base.annotation.workers.contracts import WorkOutcome, WorkRequest
from tests.support.tasks.annotation import record_stage
from tests.support.tasks.screening import (
    Example,
    controller_for,
)
from tests.support.tasks.screening import example as example


@pytest.mark.parametrize(
    "failure", ["timed_out", "failed", "validation_failed", "quota"]
)
def test_cli_retries_screening_with_new_worker_attempt(
    example: Example,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure: str,
) -> None:
    from src.tasks.annotation import __main__ as cli
    from src.tasks.annotation import controller as controller_module

    controller = controller_for(example)
    layout = example.layout
    data = OperationInput(
        plan=controller.runtime.plan,
        operation=ScreenOperation(source_id=example.source.source_id),
    )
    stage = record_stage(
        controller, data, results=(example.request.prepared_input,), exited=True
    )
    launch = annotation_reference(
        layout, layout.artifact_path(stage).parent / "launch.json"
    )

    def screen_stage(self: Controller, operation: OperationInput) -> dict[str, Any]:
        assert operation == data
        state: dict[str, Any] = self.stages.status(launch)
        return state

    monkeypatch.setattr(Controller, "operation", screen_stage)
    request = WorkRequest(
        adapter="source_screening",
        adapter_version="v1",
        stage="screen",
        subject_id=example.source.source_id,
        payload=example.request.prepared_input,
        inputs=(),
    )
    success = (
        "import pathlib; pathlib.Path('result.json').write_text('{}'); "
        'print(\'{"type":"thread.started","thread_id":"synthetic"}\'); '
        'print(\'{"type":"turn.completed"}\')'
    )
    controller.pool.test_command = (
        sys.executable,
        "-c",
        "import time; time.sleep(30)"
        if failure == "timed_out"
        else "raise SystemExit(1)"
        if failure == "failed"
        else 'print(\'{"type":"error","message":"usage limit exceeded"}\')'
        if failure == "quota"
        else success,
    )
    if failure == "timed_out":
        controller.pool.timeout = 0.1

    def reject(*args: Any) -> WorkOutcome:
        raise ValueError("synthetic validation failure")

    monkeypatch.setattr(
        "src.tasks.annotation.screening.ScreeningAdapter.validate", reject
    )
    controller.pool.start(request)
    deadline = time.monotonic() + 120
    row = controller.pool.reconcile(request)
    while row["state"] in {"running", "exited"} and time.monotonic() < deadline:
        time.sleep(0.02)
        row = controller.pool.reconcile(request)
    assert row["state"] == failure
    first_attempt = row["current_attempt"]
    restarted = Controller(layout, controller.runtime)
    restarted.pool.test_command = (sys.executable, "-c", success)
    restarted.cycle()
    assert (
        restarted.pool.ledger.task(request.work_id)["current_attempt"] == first_attempt
    )
    assert restarted.status()["state"] == "blocked"

    def finalize(
        self: Any,
        layout: AnnotationLayout,
        plan: CampaignPlan,
        request: WorkRequest,
        directory: Path,
        *args: Any,
    ) -> WorkOutcome:
        request_ref = annotation_reference(layout, directory / "request.json")
        body = read_document(layout, request_ref, ScreeningRequest)
        detail = request_preview(layout, body, start=0.0, stop=15.0, step=0.5)
        retry_example = Example(
            layout,
            Screening(Collection(layout, plan)),
            example.source,
            request_ref,
            body,
            detail,
            read_document(layout, detail, PreviewReceipt),
        )
        return WorkOutcome(
            status="complete", receipt=retry_example.finish(name="worker-retry")
        )

    monkeypatch.setattr(
        "src.tasks.annotation.screening.ScreeningAdapter.validate", finalize
    )
    monkeypatch.setattr(
        controller_module, "Controller", lambda layout, runtime: restarted
    )
    runtime = write_document(
        layout, layout.path("campaigns", "fixture", "runtime.json"), controller.runtime
    )
    argv = [
        "annotation",
        "retry-screen",
        "--runtime",
        str(layout.artifact_path(runtime)),
        "--sha256",
        runtime.digest,
        "--test-root",
        str(layout.root),
        "--source-id",
        example.source.source_id,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    if failure == "quota":
        cli.main()
        assert json.loads(capsys.readouterr().out)["state"] == "waiting"
        assert (
            restarted.pool.ledger.task(request.work_id)["current_attempt"]
            == first_attempt
        )
        with restarted.pool.ledger.registry.transaction() as db:
            assert (
                db.execute("SELECT count(*) FROM worker_campaign_stops").fetchone()[0]
                == 1
            )
        monkeypatch.setattr(sys, "argv", [*argv, "--resume-quota"])
    cli.main()
    assert json.loads(capsys.readouterr().out)["state"] in {"running", "complete"}
    deadline = time.monotonic() + 120
    row = restarted.pool.reconcile(request)
    while row["state"] in {"running", "exited"} and time.monotonic() < deadline:
        time.sleep(0.02)
        row = restarted.pool.reconcile(request)
    assert row["state"] == "complete"
    assert row["current_attempt"] == f"{request.work_id}-0002"
    with restarted.pool.ledger.registry.transaction() as db:
        attempts = db.execute(
            "SELECT number,state FROM worker_attempts WHERE work_id=? ORDER BY number",
            (request.work_id,),
        ).fetchall()
        assert [tuple(attempt) for attempt in attempts] == [
            (1, failure),
            (2, "complete"),
        ]
        assert (
            db.execute("SELECT count(*) FROM worker_campaign_stops").fetchone()[0] == 0
        )
