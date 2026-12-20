from __future__ import annotations

import pytest

from src.tasks.annotation.contracts import (
    AnnotationContinuation,
)
from src.tasks.annotation.recovery import recover_annotation
from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    artifact_lock,
    read_document,
)
from src.tasks.base.annotation.contracts import ArtifactRef, canonical_bytes
from src.tasks.base.annotation.editing.contracts import Revision
from tests.support.tasks.annotation_cases.local_controller_fixtures import (
    controller_for,
    ended,
    save,
)
from tests.support.tasks.annotation_cases.local_controller_fixtures import (
    session as session,
)
from tests.support.tasks.blank_agent import BlankSession


@pytest.mark.parametrize(
    ("damage", "interrupt"), [("missing", False), ("corrupt", False), ("corrupt", True)]
)
def test_tick_finalizes_repaired_progress_without_losing_hold(
    session: BlankSession,
    monkeypatch: pytest.MonkeyPatch,
    damage: str,
    interrupt: bool,
) -> None:
    from src.tasks.annotation.contracts import RecoveryInput, RetryWorker
    from src.tasks.annotation.recovery import recover

    save(session, 3)
    revision = session.store.current()[0]
    payload = read_document(session.layout, revision, Revision).payload
    path = session.layout.artifact_path(payload)
    original = path.read_bytes()
    if damage == "missing":
        path.unlink()
    else:
        path.write_bytes(b"invalid annotation")
    ended(session)
    controller = controller_for(session)
    after = session.launch.attempt
    reference = session.receipt.registrations[0].request
    decision_path = session.layout.path(
        "campaigns",
        session.plan.campaign_id,
        "workflow",
        "continuations",
        session.request.work_id,
        after + ".json",
    )

    for _ in range(2):
        progress = controller.production.cycle()
        (camera,) = [r for r in progress["reviews"] if r["current_attempt"] == after]
        assert camera["state"] == "invalid_saved_progress"
        assert camera.get("completion") is None
        assert not (session.store.directory / "completion.json").exists()
    hold_ref = annotation_reference(session.layout, decision_path)
    hold = read_document(session.layout, hold_ref, AnnotationContinuation)
    assert (hold.action, hold.state, hold.after_attempt) == (
        "hold",
        "invalid_saved_progress",
        after,
    )
    assert "invalid saved progress" in hold.reason

    path.write_bytes(original)
    with pytest.raises(ValueError, match="already complete; run a tick"):
        recover(
            controller,
            RecoveryInput(
                plan=controller.runtime.plan,
                reason="saved annotation has been repaired",
                operation=RetryWorker(request=reference, after_attempt=after),
            ),
        )

    restarted = controller_for(session)

    def no_restart(request, **_kwargs):
        assert request.work_id != session.request.work_id
        # The other registered camera is outside this recovery contract.
        return None

    monkeypatch.setattr(restarted.pool, "start", no_restart)
    if interrupt:
        from src.tasks.ball_detection.annotation.video.agent.store import (
            VideoRevisionStore,
        )

        def interrupted(*_args, **_kwargs):
            raise RuntimeError("interrupted completion after saving the decision")

        with monkeypatch.context() as patch:
            patch.setattr(VideoRevisionStore, "complete", interrupted)
            with pytest.raises(RuntimeError, match="interrupted completion"):
                restarted.production.cycle()
        assert session.store.current() == (revision, None)
        saved = read_document(
            session.layout,
            annotation_reference(
                session.layout, decision_path.with_suffix("") / "completion.json"
            ),
            AnnotationContinuation,
        )
        assert (saved.action, saved.after_attempt, saved.revision) == (
            "complete",
            after,
            revision,
        )
        restarted = controller_for(session)
        monkeypatch.setattr(restarted.pool, "start", no_restart)

    progress = restarted.production.cycle()
    (camera,) = [r for r in progress["reviews"] if r["current_attempt"] == after]
    assert camera["state"] == "complete"
    assert camera["worker_state"] == "timed_out"
    assert camera["summary"]["final_unknown"] == 3
    completion = ArtifactRef.model_validate(camera["completion"])
    receipt = session.store.validate_completion(completion, revision)
    assert (receipt.annotation, receipt.actor) == (payload, session.actor)
    complete_ref = ArtifactRef.model_validate(camera["continuation"])
    assert complete_ref != hold_ref
    decision = read_document(session.layout, complete_ref, AnnotationContinuation)
    assert (decision.action, decision.after_attempt, decision.revision) == (
        "complete",
        after,
        revision,
    )
    assert session.store.current() == (revision, completion)
    repeated = restarted.production.cycle()
    (camera,) = [r for r in repeated["reviews"] if r["current_attempt"] == after]
    assert (camera["state"], camera["completion"]) == (
        "complete",
        completion.model_dump(mode="json"),
    )
    assert session.store.current()[0] == revision
    assert read_document(session.layout, hold_ref, AnnotationContinuation) == hold
    assert len(restarted.pool.ledger.history(session.plan, session.request)) == 1
    completed = next(
        row for row in restarted.status()["reviews"] if row["current_attempt"] == after
    )
    assert completed["state"] == "complete"


@pytest.mark.parametrize(("state", "count"), [("timed_out", 1), ("cancelled", 3)])
def test_repaired_hold_does_not_automatically_retry_or_bypass_cancellation(
    session: BlankSession,
    monkeypatch: pytest.MonkeyPatch,
    state: str,
    count: int,
) -> None:
    save(session, count)
    revision = session.store.current()[0]
    payload = read_document(session.layout, revision, Revision).payload
    path = session.layout.artifact_path(payload)
    original = path.read_bytes()
    path.write_bytes(b"invalid annotation")
    ended(session, state)
    controller = controller_for(session)
    reference = session.receipt.registrations[0].request
    result = recover_annotation(
        session.layout, controller.production.policy, controller.pool, reference
    )
    assert result["state"] == "invalid_saved_progress"
    (decision_path,) = session.layout.path(
        "campaigns",
        session.plan.campaign_id,
        "workflow",
        "continuations",
        session.request.work_id,
    ).glob("*.json")
    hold_ref = annotation_reference(session.layout, decision_path)
    path.write_bytes(original)
    monkeypatch.setattr(
        controller.pool,
        "start",
        lambda *_a, **_k: pytest.fail("repaired hold must not launch a worker"),
    )
    progress = controller.production.cycle()
    (camera,) = [
        r for r in progress["reviews"] if r["current_attempt"] == session.launch.attempt
    ]
    assert progress["state"] == "blocked"
    assert camera["worker_state"] == state
    assert camera["completion"] is None
    assert session.store.current() == (revision, None)
    assert annotation_reference(session.layout, decision_path) == hold_ref
    assert not (decision_path.with_suffix("") / "completion.json").exists()
    assert len(controller.pool.ledger.history(session.plan, session.request)) == 1


@pytest.mark.parametrize("after_authorization", [False, True])
def test_controller_restart_recovers_both_sides_of_retry_authorization(
    session: BlankSession,
    monkeypatch: pytest.MonkeyPatch,
    after_authorization: bool,
) -> None:
    save(session)
    ended(session)
    controller = controller_for(session)
    pool = controller.production.pool
    original = pool.authorize_retry

    def interrupted(*args, **kwargs):
        if after_authorization:
            original(*args, **kwargs)
        raise RuntimeError("interrupted authorization boundary")

    monkeypatch.setattr(pool, "authorize_retry", interrupted)
    reference = session.receipt.registrations[0].request
    with pytest.raises(RuntimeError, match="interrupted authorization"):
        recover_annotation(
            session.layout, controller.production.policy, pool, reference
        )
    assert pool.ledger.task(session.request.work_id)["state"] == (
        "ready" if after_authorization else "timed_out"
    )
    restarted = controller_for(session)
    result = recover_annotation(
        session.layout,
        restarted.production.policy,
        restarted.production.pool,
        reference,
    )
    assert result["state"] == "ready"
    assert restarted.production.policy == controller.production.policy
    assert (
        pool.ledger.task(session.request.work_id)["current_attempt"]
        == session.launch.attempt
    )
    assert len(pool.ledger.history(session.plan, session.request)) == 1


def test_timeout_uses_committed_head_after_interruption_during_save(
    session: BlankSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.tasks.ball_detection.annotation.video.agent.store import VideoRevisionStore

    save(session)
    committed = session.store.current()[0]
    with monkeypatch.context() as patch:

        def interrupted(*_a, **_k):
            raise RuntimeError("stop before head transaction commits")

        patch.setattr(VideoRevisionStore, "_protect", interrupted)
        with pytest.raises(RuntimeError, match="head transaction"):
            save(session, 3)
    assert session.store.current()[0] == committed
    ended(session)
    controller = controller_for(session)
    result = recover_annotation(
        session.layout,
        controller.production.policy,
        controller.production.pool,
        session.receipt.registrations[0].request,
    )
    assert result["state"] == "ready"
    assert (result["processed_after"], result["summary"]["unprocessed"]) == (1, 2)


def test_concurrent_explicit_retry_supersedes_the_old_automatic_decision(
    session: BlankSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save(session)
    ended(session)
    controller = controller_for(session)

    def retry_first(*_a, **_k):
        session.prepare(2)
        raise ValueError("worker attempt changed")

    monkeypatch.setattr(controller.pool, "authorize_retry", retry_first)
    result = recover_annotation(
        session.layout,
        controller.production.policy,
        controller.pool,
        session.receipt.registrations[0].request,
    )
    assert (result["state"], result["current_attempt"]) == (
        "running",
        session.launch.attempt,
    )
    assert [
        h.state for h in controller.pool.ledger.history(session.plan, session.request)
    ] == ["timed_out", "running"]


def test_cancellation_after_automatic_decision_requires_explicit_retry(
    session: BlankSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save(session)
    ended(session)
    controller = controller_for(session)
    pool = controller.pool
    reference = session.receipt.registrations[0].request
    after = session.launch.attempt
    decision_path = session.layout.path(
        "campaigns",
        session.plan.campaign_id,
        "workflow",
        "continuations",
        session.request.work_id,
        after + ".json",
    )
    original = pool.authorize_retry
    saved_decision = b""
    cancellation = "operator cancelled while timeout continuation was being authorized"

    def cancel_before_authorization(request, **kwargs):
        nonlocal saved_decision
        # The decision is durable and its locks have been released. Model only
        # the final locked commit of a stop that began while this attempt ran.
        saved_decision = decision_path.read_bytes()
        decision = AnnotationContinuation.model_validate_json(saved_decision)
        assert decision.action == "continue" and decision.after_attempt == after
        with (
            artifact_lock(session.layout, "worker-" + request.work_id),
            artifact_lock(session.layout, "worker-services-" + request.work_id),
        ):
            assert pool._mark(
                request.work_id,
                "cancelled",
                cancellation,
                attempt=after,
                from_states=("timed_out",),
            )
        return original(request, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pool, "authorize_retry", cancel_before_authorization)
        result = recover_annotation(
            session.layout, controller.production.policy, pool, reference
        )
    assert (result["state"], result["current_attempt"], result["reason"]) == (
        "cancelled",
        after,
        cancellation,
    )
    assert pool.ledger.task(session.request.work_id)["state"] == "cancelled"
    assert decision_path.read_bytes() == saved_decision

    restarted = controller_for(session)
    monkeypatch.setattr(
        restarted.pool,
        "start",
        lambda *_a, **_k: pytest.fail("cancelled work must not launch automatically"),
    )
    # Exercise the actual scheduling tick without charging this unit test's
    # unrelated pytest imports to the controller's production PSS inventory.
    progress = restarted.production.cycle()
    assert progress["state"] == "blocked"
    (camera,) = [r for r in progress["reviews"] if r["current_attempt"] == after]
    assert (camera["state"], camera["reason"]) == ("cancelled", cancellation)
    assert restarted.status()["state"] == "blocked"
    assert [h.state for h in pool.ledger.history(session.plan, session.request)] == [
        "cancelled"
    ]
    assert decision_path.read_bytes() == saved_decision
    # The default manual authorization still accepts an explicit cancelled retry.
    manual = restarted.pool.authorize_retry(
        session.request, after_attempt=after, reason="explicitly retry cancelled work"
    )
    assert (manual["state"], manual["current_attempt"]) == ("ready", after)


def test_quota_requires_recorded_resume_and_explicit_retry(
    session: BlankSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.tasks.annotation.contracts import (
        RecoveryInput,
        RecoveryReceipt,
        ResumeWorkers,
        RetryWorker,
    )
    from src.tasks.annotation.recovery import recover

    # Even a fully saved revision must not bypass a quota stop. Without a
    # completion receipt, an explicit retry can recover the final decision.
    save(session, 3)
    ended(session, "quota")
    controller = controller_for(session)
    result = recover_annotation(
        session.layout,
        controller.production.policy,
        controller.pool,
        session.receipt.registrations[0].request,
    )
    assert result["state"] == "quota"
    resume = RecoveryInput(
        plan=controller.runtime.plan,
        reason="service capacity restored",
        operation=ResumeWorkers(),
    )
    resumed = recover(controller, resume)
    assert (
        read_document(session.layout, resumed, RecoveryReceipt).worker_attempt is None
    )
    launched = []

    def start(request, *, retry):
        launched.append((request, retry))
        return "explicit-next-attempt"

    monkeypatch.setattr(controller.pool, "start", start)
    retry = RecoveryInput(
        plan=controller.runtime.plan,
        reason="service capacity restored",
        operation=RetryWorker(
            request=session.receipt.registrations[0].request,
            after_attempt=session.launch.attempt,
        ),
    )
    reference = recover(controller, retry)
    assert (
        read_document(session.layout, reference, RecoveryReceipt).worker_attempt
        == "explicit-next-attempt"
    )
    assert recover(controller, retry) == reference
    monkeypatch.setattr(
        controller.pool.ledger,
        "resume_campaign",
        lambda *_: pytest.fail("replaying a receipt must not resume workers again"),
    )
    for request, receipt_ref in ((resume, resumed), (retry, reference)):
        path = session.layout.artifact_path(receipt_ref)
        saved = read_document(session.layout, receipt_ref, RecoveryReceipt)
        legacy = {**saved.model_dump(mode="json"), "learning_request": None}
        payload = canonical_bytes(legacy) + b"\n"
        path.write_bytes(payload)
        assert recover(controller, request) == annotation_reference(session.layout, path)
        assert path.read_bytes() == payload

        legacy["learning_request"] = saved.request.model_dump(mode="json")
        path.write_bytes(canonical_bytes(legacy) + b"\n")
        with pytest.raises(ValueError, match="learning_request"):
            recover(controller, request)
    assert launched == [(session.request, True)]


def test_completed_cameras_wait_for_the_last_service_stage_to_release_ownership(
    session: BlankSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.tasks.annotation.__main__ import run_finished

    controller = controller_for(session)
    path = session.layout.path(
        "campaigns", session.plan.campaign_id, "jobs", "stage", "launch.json"
    )
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    monkeypatch.setattr(
        controller.jobs.stages, "status", lambda ref: {"state": "draining"}
    )
    progress = controller._stage_status({"state": "complete", "live": False})
    assert progress["state"] == "reviewing" and progress["live"]
    assert not run_finished(progress)
    monkeypatch.setattr(
        controller.jobs.stages, "status", lambda ref: {"state": "succeeded"}
    )
    progress = controller._stage_status({"state": "complete", "live": False})
    assert progress["state"] == "complete" and not progress["live"]
    assert run_finished(progress)
