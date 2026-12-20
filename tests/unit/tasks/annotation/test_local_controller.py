from __future__ import annotations

from pathlib import Path

import pytest

from src.tasks.annotation.contracts import (
    AnnotationContinuation,
)
from src.tasks.annotation.recovery import recover_annotation
from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    read_document,
)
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
    ("scenario", "state", "action", "detail"),
    [
        ("partial", "ready", "continue", "newly processed"),
        ("complete_unknown", "complete", "complete", "durably processed"),
        ("no_progress", "timed_out", "hold", "no new processed-frame"),
        ("missing", "invalid_saved_progress", "hold", "invalid saved progress"),
        ("corrupt", "invalid_saved_progress", "hold", "invalid saved progress"),
        ("quota", "quota", "hold", "explicitly resume"),
        ("failed", "failed", "hold", "external service failure"),
        ("cancelled", "cancelled", "hold", "explicit retry"),
    ],
)
def test_automatic_policy_distinguishes_completion_progress_and_abnormal_stops(
    session: BlankSession,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    state: str,
    action: str,
    detail: str,
) -> None:
    if scenario != "no_progress":
        save(session, 3 if scenario == "complete_unknown" else 1)
    if scenario in {"missing", "corrupt"}:
        payload = read_document(
            session.layout, session.store.current()[0], Revision
        ).payload
        path = session.layout.artifact_path(payload)
        if scenario == "missing":
            path.unlink()
        else:
            path.write_bytes(b"invalid annotation")
    ended(
        session,
        scenario if scenario in {"quota", "failed", "cancelled"} else "timed_out",
    )
    controller = controller_for(session)
    pool = controller.production.pool
    monkeypatch.setattr(
        pool, "start", lambda *_a, **_k: pytest.fail("authorization must not launch")
    )
    reference = session.receipt.registrations[0].request
    result = recover_annotation(
        session.layout, controller.production.policy, pool, reference
    )
    assert result["state"] == state
    assert detail in result["reason"]
    from src.tasks.annotation.__main__ import run_finished
    from src.tasks.annotation.production import LocalAnnotationWorkflow

    # One stopped camera must not end the run while another still needs services.
    live = LocalAnnotationWorkflow.summarize(
        [result, {"state": "running", "worker_state": "running"}]
    )
    assert live["live"] and not run_finished(live)
    settled = LocalAnnotationWorkflow.summarize(
        [result, {"state": "complete", "worker_state": "complete"}]
    )
    assert run_finished(settled) == (action != "continue")
    (decision_path,) = session.layout.path(
        "campaigns",
        session.plan.campaign_id,
        "workflow",
        "continuations",
        session.request.work_id,
    ).glob("*.json")
    decision = read_document(
        session.layout,
        annotation_reference(session.layout, decision_path),
        AnnotationContinuation,
    )
    assert decision.action == action
    assert decision.after_attempt == session.launch.attempt
    repeated = recover_annotation(
        session.layout, controller.production.policy, pool, reference
    )
    assert repeated["state"] == state
    assert len(pool.ledger.history(session.plan, session.request)) == 1
    if scenario == "partial":
        assert (
            decision.processed_before,
            decision.processed_after,
            decision.remaining,
        ) == (0, 1, 2)
        assert pool.ledger.task(session.request.work_id)["reason"] == decision.reason
    if scenario == "complete_unknown":
        from src.tasks.annotation.contracts import RecoveryInput, RetryWorker
        from src.tasks.annotation.recovery import recover

        assert result["summary"]["final_unknown"] == 3
        assert session.store.current()[1] is not None
        assert repeated["completion"] == result["completion"]
        assert pool.ledger.task(session.request.work_id)["state"] == "timed_out"
        with pytest.raises(ValueError, match="already complete"):
            recover(
                controller,
                RecoveryInput(
                    plan=controller.runtime.plan,
                    reason="must not restart final unknowns",
                    operation=RetryWorker(
                        request=reference, after_attempt=session.launch.attempt
                    ),
                ),
            )


def test_local_controller_rejects_short_test_timeout_as_production_policy(
    tmp_path: Path,
) -> None:
    session = BlankSession(tmp_path / "annotation")
    with pytest.raises(ValueError, match="5400 seconds"):
        controller_for(session)
