from __future__ import annotations

import json

import pytest

from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    read_document,
    write_document,
)
from src.tasks.base.annotation.contracts import (
    FrameRange,
)
from src.tasks.base.annotation.editing import Revision
from src.tasks.base.annotation.storage import StorageCatalog
from src.tasks.base.annotation.telemetry.contracts import TelemetryReport
from src.tasks.base.annotation.workers.contracts import AttemptResult, Launch
from src.tasks.base.annotation.workers.review.contracts import (
    EditRequest,
    HandoffRequest,
    ReviewWorkerInput,
)
from src.tasks.base.annotation.workers.review.service import (
    execute_service,
    service_input,
)
from src.tasks.base.annotation.workers.services import ServiceRequest
from tests.support.tasks.ball_detection.review_session import session as session
from tests.support.tasks.ball_detection.review_worker import ReviewSession


def test_ball_input_pin_and_retry_inputs_include_media_prediction_and_edit_evidence(
    session: ReviewSession,
) -> None:
    env = session.env
    protected = {
        ref
        for pin in StorageCatalog(env.layout).snapshot().protections
        for ref in pin.references
    }
    assert env.manifest.media in protected
    assert env.manifest.source.media in protected
    assert env.context.prediction in protected
    image = session.image(1)
    edit = session.confirm(image, 1, 2)
    session.open(2)
    launch = read_document(env.layout, env.actor, Launch)
    revision = read_document(env.layout, edit.revision, Revision)
    assert edit.revision in launch.prepared.inputs
    assert revision.payload in launch.prepared.inputs
    assert edit.command in launch.prepared.inputs
    assert image.image in launch.prepared.inputs
    assert image.metadata in launch.prepared.inputs


@pytest.mark.parametrize(
    "tamper", ["inbox", "input", "launch", "outside_edit", "ended"]
)
def test_services_reject_foreign_or_inactive_attempts(
    session: ReviewSession, tamper: str
) -> None:
    env = session.env
    ref = session.request_service(
        "review_handoff", HandoffRequest(scope=FrameRange(start=1, stop=2))
    )
    if tamper == "inbox":
        ref = env.save(read_document(env.layout, ref, ServiceRequest))
    elif tamper == "input":
        service = read_document(env.layout, ref, ServiceRequest)
        changed = service.model_copy(
            update={
                "task_request": env.save(
                    read_document(env.layout, session.input, ReviewWorkerInput)
                )
            }
        )
        ref = write_document(
            env.layout,
            session.directory / "work/service-requests" / (changed.sha256 + ".json"),
            changed,
        )
    elif tamper == "launch":
        with session.ledger.registry.transaction() as db:
            db.execute(
                "UPDATE worker_tasks SET current_attempt='other' WHERE id=?",
                (session.request.work_id,),
            )
    elif tamper == "ended":
        session.evidence()
    else:
        ref = session.request_service(
            "review_edit",
            EditRequest(
                expected_revision=env.head(), changes=env.blob, reason="outside"
            ),
        )
    with pytest.raises((ValueError, FileNotFoundError)):
        execute_service(env.layout, env.plan, ref, session.services)
    assert env.head() == env.initial


def test_rendering_without_actual_image_input_cannot_adopt(
    session: ReviewSession,
) -> None:
    session.confirm(session.image(1), 1, 2)
    report = session.evidence(shown=())
    with pytest.raises(ValueError, match="actually shown"):
        session.finish(report)
    assert (
        session.env.store.current(session.env.context_ref, session.env.adapter)[1]
        is None
    )


def test_continuation_prompt_states_time_limit_and_clip_wide_progress(
    session: ReviewSession,
) -> None:
    env = session.env
    shown = session.image(1, 2)
    session.confirm(shown, 1, 3)
    session.finish(session.evidence(shown=(shown,)), status="deferred")
    session.open(2)
    launch = read_document(env.layout, env.actor, Launch)
    prompt = env.layout.artifact_path(launch.prepared.prompt).read_text()
    # The support launch allows 60 s; half of a short limit is kept in reserve.
    assert (
        "Time limit: the supervisor stops this attempt 1.0 minutes after launch. "
        "Stop starting new handoff scopes 0.5 minutes after your first command"
    ) in prompt
    progress = json.loads(
        prompt.split("Clip-wide review progress", 1)[1].split("\n")[1]
    )
    target = env.manifest.target_range
    assert (progress["target"], progress["reviewed_frames"]) == (
        {"start": target.start, "stop": target.stop},
        2,
    )
    assert (progress["verified_frames"], progress["next_review_scope"]) == (
        2,
        {"start": 3, "stop": min(target.stop, 67)},
    )
    assert "If uncertain or out of budget" not in prompt
    assert "The unit of work is this clip's whole target interval." in prompt


@pytest.mark.parametrize("tamper", ["report", "response_page"])
def test_unusable_telemetry_still_rejects_corrupted_references(
    session: ReviewSession,
    tamper: str,
) -> None:
    session.confirm(session.image(1), 1, 2)
    ref = session.evidence(status="cancelled", evidence_issue="conflicting_response")
    report = read_document(session.env.layout, ref, TelemetryReport)
    session.env.layout.artifact_path(
        ref if tamper == "report" else report.pages[0]
    ).write_bytes(b"corrupted")
    session.state("cancelled")
    with pytest.raises(ValueError, match="size changed|hash changed"):
        session.open(2)


def test_history_rejects_cross_attempt_telemetry_and_final_receipts(
    session: ReviewSession,
) -> None:
    env = session.env
    report = session.evidence()
    session.finish(report, status="deferred")
    old = session.directory
    session.open(2)
    write_document(env.layout, session.directory / "telemetry.ref.json", report)
    with pytest.raises(ValueError, match="another launch/exit"):
        session.ledger.history(env.plan, session.request)
    (session.directory / "telemetry.ref.json").unlink()
    final = read_document(
        env.layout,
        annotation_reference(env.layout, old / "result.receipt.json"),
        AttemptResult,
    )
    write_document(env.layout, session.directory / "result.receipt.json", final)
    with pytest.raises(ValueError, match="another launch/exit"):
        session.ledger.history(env.plan, session.request)


def test_parameters_cannot_inject_overlay_or_unbounded_input(
    session: ReviewSession,
) -> None:
    image = session.image(1)
    original = next((session.directory / "work/service-requests").glob("*.json"))
    service = json.loads(original.read_bytes())
    service["parameters"]["tiles"][0]["drawings"] = [
        {"kind": "point", "x": 2.0, "y": 3.0}
    ]
    changed = ServiceRequest.model_validate_json(json.dumps(service))
    ref = write_document(
        session.env.layout,
        session.directory / "work/service-requests" / (changed.sha256 + ".json"),
        changed,
    )
    with pytest.raises(ValueError, match="Extra inputs"):
        execute_service(session.env.layout, session.env.plan, ref, session.services)
    oversized = ref.model_copy(update={"size_bytes": 32769})
    with pytest.raises(ValueError, match="byte limit"):
        service_input(session.env.layout, oversized)
    assert image in session.worker.telemetry_images(
        session.env.layout, session.env.plan, session.request, session.directory
    )
