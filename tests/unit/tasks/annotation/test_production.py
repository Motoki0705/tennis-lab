"""Campaign policies do not need real annotations or a worker registry."""

from typing import Any
from unittest.mock import Mock

import pytest

from src.tasks.annotation.reviews import require_supported
from src.tasks.base.annotation.contracts import ArtifactRef, content_digest
from src.tasks.base.annotation.plan import LearningPlan
from src.tasks.base.annotation.workers.contracts import WorkRequest

BLOB = ArtifactRef(role="annotation", path="fixture", digest="a" * 64, size_bytes=1)


def test_production_rejects_a_learning_plan() -> None:
    task = Mock(
        task="ball",
        learning=LearningPlan(recipe=BLOB, validation=BLOB, selection_policy=None),
    )
    task.products = [
        Mock(product="frames", dataset_task="ball_detection", component="frames")
    ]
    with pytest.raises(ValueError, match="ends at publication"):
        require_supported(Mock(phase="production", tasks=(task,)))


def test_production_holds_new_reviews_but_serves_live_and_authorized_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.tasks.annotation.production as production_module

    production = Mock()
    names = ("deferred", "running", "authorized", "fresh")
    works = {
        name: WorkRequest(
            adapter="ball_review",
            adapter_version="v1",
            stage="review",
            subject_id=content_digest(name),
            payload=BLOB,
            inputs=(),
        )
        for name in names
    }
    refs = {name: BLOB.model_copy(update={"path": name}) for name in names}
    rows: dict[str, dict[str, Any]] = {
        "deferred": {"state": "deferred", "reason": "stop", "current_attempt": "a1"},
        "running": {"state": "running", "reason": None, "current_attempt": "b1"},
        "authorized": {"state": "ready", "reason": "go", "current_attempt": "c1"},
        "fresh": {"state": "ready", "reason": None, "current_attempt": None},
    }
    by_subject = {work.subject_id: name for name, work in works.items()}
    started: list[str] = []
    served: list[str] = []

    class Pool:
        def register(self, request: WorkRequest) -> None:
            assert request.subject_id in by_subject

        def reconcile(self, request: WorkRequest) -> dict[str, Any]:
            return rows[by_subject[request.subject_id]]

        def start(self, request: WorkRequest) -> str:
            name = by_subject[request.subject_id]
            started.append(name)
            rows[name] = {"state": "running", "reason": None, "current_attempt": "c2"}
            return "c2"

    monkeypatch.setattr(
        production_module, "requests", lambda *args: tuple(refs.values())
    )
    monkeypatch.setattr(
        production_module,
        "read_document",
        lambda layout, ref, kind: works[ref.path],
    )
    monkeypatch.setattr(production, "pool", Pool())
    monkeypatch.setattr(
        production,
        "services",
        lambda request, row, pool: served.append(by_subject[request.subject_id]),
    )

    result = production_module.ProductionWorkflow._cycle(production)

    assert result["state"] == "blocked"
    assert started == ["authorized"]
    assert served == ["deferred", "running", "authorized"]
    assert result["reviews"][3] == {
        "state": "held",
        "reason": "new reviews wait for decisions on stopped reviews",
    }
    assert [row["state"] for row in result["failures"]] == ["deferred"]


@pytest.mark.parametrize(
    ("status", "finished"),
    [
        ({"state": "blocked", "live": True}, False),
        ({"state": "blocked", "live": False}, True),
        ({"state": "running", "live": True}, False),
        ({"state": "pending", "live": False}, False),
        ({"state": "complete", "live": False}, True),
        ({"state": "preview_ready", "live": False}, True),
        ({"state": "budget_stopped", "reason": "stop", "progress": {}}, True),
    ],
)
def test_run_reports_a_blocked_campaign_only_after_live_work_settles(
    status: dict[str, Any], finished: bool
) -> None:
    from src.tasks.annotation.__main__ import run_finished

    assert run_finished(status) is finished
