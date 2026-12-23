from __future__ import annotations

import sys
import time
from typing import Literal

import pytest

from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    read_document,
    write_document,
)
from src.tasks.base.annotation.contracts import (
    ArtifactRef,
)
from src.tasks.base.annotation.workers.contracts import AttemptResult
from src.tasks.base.annotation.workers.pool import WorkerPool
from src.tasks.base.annotation.workers.review.service import (
    execute_service,
)
from src.tasks.base.annotation.workers.services import ServiceReply, ServiceRequest
from src.utils.paths import PROJECT_ROOT
from tests.support.tasks.ball_detection.review_session import session as session
from tests.support.tasks.ball_detection.review_worker import ReviewSession


@pytest.mark.parametrize("show_image", [True, False])
@pytest.mark.parametrize(
    "evidence_issue", [None, "missing_model", "conflicting_response"]
)
def test_supervised_worker_services_rollout_and_adoption_protocol(
    session: ReviewSession,
    monkeypatch: pytest.MonkeyPatch,
    show_image: bool,
    evidence_issue: Literal["missing_model", "conflicting_response"] | None,
) -> None:
    env = session.env
    if evidence_issue:
        session.evidence(status="cancelled", evidence_issue=evidence_issue)
    session.state("failed")  # First attempt has no claims; retry through the real pool.
    binary = env.layout.repository / "synthetic-codex"
    binary.write_text(
        f"#!{sys.executable}\nimport sys, runpy\nsys.path.insert(0, {str(PROJECT_ROOT)!r})\nmodule = runpy.run_path({str(PROJECT_ROOT / 'tests/support/tasks/ball_detection/review_worker.py')!r})\nmodule['run_synthetic_cli'](show_image={show_image!r})\n"
    )
    binary.chmod(0o700)
    codex_home = env.layout.repository / "synthetic-codex-home"
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    pool = WorkerPool(
        env.layout,
        env.plan,
        (session.worker,),
        codex_binary=str(binary),
        codex_home=codex_home,
        timeout_seconds=120,
    )
    assert pool.start(session.request, retry=True)
    directory = session.directory.with_name("attempt-0002")
    deadline = time.monotonic() + 120
    try:
        while True:
            state = pool.reconcile(session.request)
            if state["state"] not in {"running", "exited"}:
                break
            for path in (directory / "work/service-requests").glob("*.json"):
                service_ref = annotation_reference(env.layout, path)
                service = read_document(env.layout, service_ref, ServiceRequest)
                reply = directory / "services" / service.sha256 / "reply.json"
                if not reply.exists():
                    result = execute_service(
                        env.layout, env.plan, service_ref, session.services
                    )
                    write_document(
                        env.layout,
                        reply,
                        ServiceReply(
                            request_digest=service.sha256,
                            status="succeeded",
                            result=result,
                            reason=None,
                        ),
                    )
            assert time.monotonic() < deadline, state
            time.sleep(0.02)
        assert state["state"] == ("complete" if show_image else "validation_failed"), (
            state
        )
        if show_image:
            final = read_document(
                env.layout,
                ArtifactRef.model_validate_json(state["result"]),
                AttemptResult,
            )
            assert final.telemetry is not None and final.outcome.adoption is not None
            assert pool.reconcile(session.request)["state"] == "complete"
        else:
            assert "actually shown" in state["reason"]
            assert env.store.current(env.context_ref, env.adapter)[1] is None
    finally:
        if pool.ledger.task(session.request.work_id)["state"] in {"running", "exited"}:
            pool.stop(session.request, reason="synthetic test teardown")
