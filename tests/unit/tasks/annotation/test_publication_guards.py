"""Keep publication gates independent of the controller, registry and workers."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.tasks.annotation import production, reviews
from src.tasks.annotation.benchmark import runner
from src.tasks.ball_detection.generate_dataset.publishing import adopted
from src.tasks.base.annotation.contracts import ArtifactRef


def ref(name: str) -> ArtifactRef:
    return ArtifactRef(role="annotation", path=name, digest="a" * 64, size_bytes=1)


@pytest.fixture
def workflow(monkeypatch: pytest.MonkeyPatch) -> Mock:
    # No new workers. Only the immutable evidence from already reviewed work matters.
    monkeypatch.setattr(production, "requests", lambda *_: ())
    flow = Mock()
    flow.runtime.plan = ref("plan")
    flow.publication_failures.return_value = []
    return flow


@pytest.mark.parametrize(
    "state,expected", [("running", "reviewing"), ("failed", "blocked")]
)
def test_unverified_input_never_closes_or_publishes(
    workflow, monkeypatch, state, expected
):
    workflow.publication_failures.return_value = [{"state": state}]
    close = Mock(return_value=None)
    monkeypatch.setattr(production, "close_reviews", close)

    assert production.ProductionWorkflow._cycle(workflow)["state"] == expected
    close.assert_not_called()
    workflow.operation.assert_not_called()


@pytest.mark.parametrize(
    "changed", ["base_snapshot", "adoptions", "added_clips", "snapshot_bytes"]
)
def test_successful_operation_with_wrong_publication_cannot_complete(
    workflow, monkeypatch, changed
):
    product = SimpleNamespace(product="frames", base_snapshot=ref("base"))
    workflow.plan.tasks = [SimpleNamespace(products=[product])]
    workflow.operation.return_value = {"state": "succeeded"}
    workflow.receipt.return_value = SimpleNamespace(
        status="complete", results=(ref("publication"),), operation=ref("operation")
    )
    publication = SimpleNamespace(
        task="ball",
        product="frames",
        base_snapshot=ref("base"),
        adoptions=(ref("sealed"),),
        added_clips=("clip-1",),
    )
    if changed == "base_snapshot":
        publication.base_snapshot = ref("other")
    elif changed == "adoptions":
        publication.adoptions = (ref("stale"),)
    elif changed == "added_clips":
        publication.added_clips = ("clip-2",)
    documents = {
        ref("publication"): publication,
        ref("review"): SimpleNamespace(
            reviews=[SimpleNamespace(request=ref("request"))]
        ),
        ref("request"): SimpleNamespace(subject_id="clip-1"),
    }
    monkeypatch.setattr(production, "close_reviews", lambda *_: ref("review"))
    monkeypatch.setattr(production, "validate_closed", lambda *_: (ref("sealed"),))
    monkeypatch.setattr(
        production, "read_document", lambda _, key, kind: documents[key]
    )
    verify = Mock(side_effect=ValueError("snapshot hash changed"))
    monkeypatch.setattr(production, "check_completion", verify)
    write = Mock()
    monkeypatch.setattr(production, "write_document", write)

    reason = "snapshot hash changed" if changed == "snapshot_bytes" else "cover exactly"
    with pytest.raises(ValueError, match=reason):
        production.ProductionWorkflow._cycle(workflow)
    write.assert_not_called()


@pytest.mark.parametrize("clips", [("a",), ("a", "a", "b"), ("a", "c")])
def test_each_prepared_clip_requires_one_review(monkeypatch, clips):
    source = SimpleNamespace(source_id="s", preparation="prepared", state="prepared")
    documents = {"prepared": SimpleNamespace(source_id="s", clips=("a", "b"))}
    for clip in ("a", "b", "c"):
        documents[clip] = SimpleNamespace(payload="context-" + clip)
        documents["context-" + clip] = SimpleNamespace(manifest=clip)
    monkeypatch.setattr(reviews, "read_document", lambda _, key, kind: documents[key])
    reviews._coverage(None, (source,), ("b", "a"))
    with pytest.raises(ValueError, match="exactly once"):
        reviews._coverage(None, (source,), clips)


def test_stale_adoption_is_rejected_even_for_same_revision(monkeypatch):
    documents = {
        "stale": SimpleNamespace(task="ball", revision="r1"),
        "r1": SimpleNamespace(context="context"),
        "context": SimpleNamespace(plan="plan", manifest="manifest"),
    }

    def read(_, key, kind):
        assert key != "manifest", "stale seal reached publication inputs"
        return documents[key]

    monkeypatch.setattr(adopted, "read_document", read)
    store = Mock()
    store.current.return_value = ("r1", "current-seal")
    monkeypatch.setattr(adopted, "RevisionStore", lambda _: store)
    with pytest.raises(ValueError, match="exact sealed adoption"):
        adopted.load_adopted(None, "stale", "plan")


def test_benchmark_must_not_register_next_condition_before_previous_completion(
    monkeypatch,
):
    benchmark = Mock(index=2)
    benchmark.completion.side_effect = [ref("first"), None]
    register = Mock()
    monkeypatch.setattr(runner, "write_document", register)
    with pytest.raises(ValueError, match="complete in order"):
        runner.BenchmarkRunner._initialize(benchmark)
    register.assert_not_called()


def test_registered_input_must_match_the_latest_successful_receipt(monkeypatch):
    from contextlib import nullcontext

    from src.tasks.annotation import controller
    from src.tasks.annotation.contracts import AcquireOperation

    source_id = "b" * 64
    source = dict(
        id=source_id, state="acquired", acquisition=ref("registered").model_dump_json()
    )
    db = Mock()
    db.execute.return_value.fetchall.side_effect = [[source], [], [source], []]
    control = Mock()
    control.collection.ledger.registry.transaction.side_effect = lambda: nullcontext(db)
    operation = SimpleNamespace(operation=AcquireOperation(source_id=source_id))
    monkeypatch.setattr(controller, "read_document", lambda *_: operation)
    success = {"state": "succeeded", "operation": ref("acquire")}
    control._stage_states.return_value = ([success], [success])
    control.receipt.return_value = SimpleNamespace(
        status="complete", results=(ref("registered"),)
    )
    assert controller.Controller.publication_failures(control) == []

    control.receipt.return_value = SimpleNamespace(
        status="complete", results=(ref("different"),)
    )
    (failure,) = controller.Controller.publication_failures(control)
    assert (failure["state"], failure["stage"], failure["subject_id"]) == (
        "unreconciled",
        "acquire",
        source_id,
    )
