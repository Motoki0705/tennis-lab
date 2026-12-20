from __future__ import annotations

import sqlite3

import pytest

from src.tasks.ball_detection.annotation.review.contracts import BallEdits
from src.tasks.ball_detection.generate_dataset.publishing.contracts import (
    PublishRequest,
)
from src.tasks.ball_detection.generate_dataset.publishing.publisher import (
    BallPublisher,
)
from src.tasks.base.annotation.artifacts import (
    read_document,
)
from src.tasks.base.annotation.benchmarks.capture import observe
from src.tasks.base.annotation.benchmarks.contracts import (
    ConditionSpec,
)
from src.tasks.base.annotation.benchmarks.inputs import (
    RegisteredInputs,
    register_inputs,
)
from src.tasks.base.annotation.collection.service import Collection
from src.tasks.base.annotation.contracts import (
    ProductOutcome,
)
from src.tasks.base.annotation.editing import ReviewContext, Revision, RevisionStore
from src.tasks.base.annotation.learning.contracts import (
    CampaignCompletion,
    TaskProducts,
)
from src.tasks.base.annotation.learning.models import ModelRegistry
from src.tasks.base.annotation.learning.validation import check_completion
from src.tasks.base.annotation.plan import (
    require_execution_layout,
)
from src.tasks.base.annotation.predictions import Predictions
from src.tasks.base.annotation.resources import (
    ResourceManager,
    ResourceRequest,
)
from src.tasks.base.annotation.storage.catalog import StorageCatalog
from tests.support.annotation_benchmarks import sample
from tests.support.tasks.annotation_resources import (
    no_hardware_telemetry as no_hardware_telemetry,
)
from tests.support.tasks.ball_detection.annotation import ProposalFixture
from tests.support.tasks.benchmark_isolation import Setup
from tests.support.tasks.benchmark_isolation import setup as setup


def test_layout_changes_domain_state_but_retains_fixed_roots(setup: Setup) -> None:
    _, _, local = setup.condition(10)
    assert (
        local.root == setup.shared.root
        and local.resolver.roots == setup.shared.resolver.roots
    )
    assert (
        local.registry
        == setup.shared.root / "campaigns/condition-10/benchmark/registry.sqlite3"
    )
    assert (
        local.path("annotations", "ball", "clip")
        == setup.shared.root / "campaigns/condition-10/benchmark/annotations/ball/clip"
    )
    assert local.artifact_path(
        setup.env.context.prediction
    ) == setup.shared.artifact_path(setup.env.context.prediction)
    assert local.shared() == setup.shared
    with pytest.raises(ValueError, match="namespace"):
        local.for_benchmark("condition-25")
    with pytest.raises(ValueError):
        setup.shared.for_benchmark("../outside")
    with pytest.raises(ValueError, match="model"):
        local.path("models", "ball")


def test_two_conditions_reuse_exact_predictions_without_mutating_original(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = setup.env.context_ref
    original_plan_bytes = setup.shared.artifact_path(setup.env.plan_ref).read_bytes()
    monkeypatch.setattr(
        ProposalFixture,
        "produce",
        lambda *_args: pytest.fail("benchmark must never infer"),
    )
    contexts = []
    for number in (10, 25):
        plan, spec_ref, local = setup.condition(number)
        receipt = register_inputs(setup.shared, spec_ref, (ProposalFixture(),))
        assert register_inputs(setup.shared, spec_ref, (ProposalFixture(),)) == receipt
        provenance = read_document(local, receipt, RegisteredInputs)
        assert provenance.borrowed[0].receipt == setup.env.context.prediction
        assert provenance.borrowed[0].clip_id == setup.env.manifest.clip_id
        assert provenance.borrowed[0].source_plan == setup.env.plan_ref
        predictions = Predictions(local, plan)
        assert predictions.completed(ProposalFixture()) == (
            setup.env.context.prediction,
        )
        context = setup.env.context.model_copy(
            update={"plan": read_document(local, spec_ref, ConditionSpec).plan}
        )
        revision = RevisionStore(local).initialize(context, setup.env.adapter)
        contexts.append(read_document(local, revision, Revision).context)
        with pytest.raises(ValueError, match="without inference"):
            predictions.run(setup.env.manifest_ref, ProposalFixture())
    assert contexts[0] != contexts[1] and original not in contexts
    assert setup.env.store.current(original, setup.env.adapter)[0] == setup.env.initial
    assert (
        setup.shared.artifact_path(setup.env.plan_ref).read_bytes()
        == original_plan_bytes
    )
    with setup.env.store.registry.transaction() as db:
        assert (
            db.execute("SELECT state FROM annotation_tasks").fetchone()[0]
            == "reviewing"
        )
        assert db.execute("SELECT count(*) FROM campaigns").fetchone()[0] == 1
    protected = StorageCatalog(setup.shared).snapshot().protections
    assert any(setup.env.manifest.media in item.references for item in protected)


def test_mixed_phase_and_layout_are_rejected(setup: Setup) -> None:
    plan, _, local = setup.condition(10)
    with pytest.raises(ValueError, match="own campaign state"):
        require_execution_layout(setup.shared, plan)
    with pytest.raises(ValueError, match="normal campaigns"):
        require_execution_layout(local, setup.env.plan)
    with pytest.raises(ValueError, match="own campaign state"):
        Predictions(setup.shared, plan)
    with pytest.raises(ValueError, match="cannot collect"):
        Collection(local, plan)


def test_new_budget_creation_is_rejected_and_existing_counters_are_shared(
    setup: Setup,
) -> None:
    plan, _, local = setup.condition(10)
    with setup.manager.registry.transaction() as db:
        db.execute("UPDATE resource_scopes SET stop_reason='disk reserve'")
    scoped = ResourceManager(local, setup.manager.reference)
    scoped.bind(plan)
    assert scoped.registry.layout == setup.shared
    assert scoped.scope == setup.manager.scope
    with scoped.registry.transaction() as db:
        assert (
            db.execute("SELECT stop_reason FROM resource_scopes").fetchone()[0]
            == "disk reserve"
        )
    with pytest.raises(ValueError, match="reuse"):
        ResourceManager.create(
            local,
            scope_id="reset",
            limits=scoped.scope.limits,
            roots=(local.repository,),
            previously_allocated_bytes=0,
            previously_used_gpu_seconds=0,
            max_pending_per_stage=50,
        )


def test_benchmark_resource_inputs_survive_reopen_and_owner_recovery(
    setup: Setup,
) -> None:
    _, condition_ref, local = setup.condition(10)
    condition = read_document(local, condition_ref, ConditionSpec)
    with sqlite3.connect(setup.shared.registry) as db:
        before = tuple(db.iterdump())
    manager = ResourceManager(local, condition.scope)
    with sqlite3.connect(setup.shared.registry) as db:
        assert tuple(db.iterdump()) == before
        assert (
            db.execute(
                "SELECT name FROM sqlite_master WHERE name='resource_input_protections'"
            ).fetchone()
            is None
        )
    request = ResourceRequest(
        request_id="benchmark-protection",
        plan=condition.plan,
        stage="review",
        pss_bytes=1,
        storage_bytes=0,
        gpu_seconds=0,
    )
    manager.submit(request, inputs=(setup.env.blob,))
    manager.submit(request, inputs=(setup.env.blob,))
    attempt_id = "resource-attempt-v1-" + manager.key(request)
    with ResourceManager(local, condition.scope).lease(request):
        ResourceManager(local, condition.scope).poll()
        protections = StorageCatalog(setup.shared).snapshot().protections
        assert any(
            item.protection_id == attempt_id and setup.env.blob in item.references
            for item in protections
        )
    # A fresh observer must initialize protection access before its recovery transaction.
    recovered = ResourceManager(local, condition.scope)
    recovered.sample()
    with recovered.registry.transaction() as db:
        assert (
            db.execute("SELECT state FROM resource_requests").fetchone()[0]
            == "abandoned"
        )
        assert (
            db.execute("SELECT count(*) FROM resource_input_protections").fetchone()[0]
            == 1
        )
    protections = StorageCatalog(setup.shared).snapshot().protections
    assert not any(item.protection_id == attempt_id for item in protections)
    assert any(setup.env.blob in item.references for item in protections)
    assert not local.registry.exists()


@pytest.mark.parametrize("entry", ["constructor", "observe"])
@pytest.mark.parametrize(
    "registration", ["absent", "different", "no_table", "no_registry"]
)
def test_benchmark_requires_registered_scope_without_creating_state(
    setup: Setup, monkeypatch: pytest.MonkeyPatch, entry: str, registration: str
) -> None:
    _, condition_ref, local = setup.condition(10)
    scope = setup.manager.scope.model_copy(
        update={"scope_id": "unregistered"}
        if registration != "different"
        else {"previously_used_gpu_seconds": 0.0}
    )
    scope_ref = setup.env.save(scope)
    condition_ref = setup.env.save(
        read_document(setup.shared, condition_ref, ConditionSpec).model_copy(
            update={"scope": scope_ref}
        )
    )
    if registration == "no_table":
        with setup.manager.registry.transaction() as db:
            db.execute("DROP TABLE resource_scopes")
    elif registration == "no_registry":
        setup.shared.registry.unlink()
    if setup.shared.registry.exists():
        with sqlite3.connect(setup.shared.registry) as db:
            before = tuple(db.iterdump())
    else:
        before = None
    monkeypatch.setattr(ResourceManager, "poll", lambda self: sample())
    with pytest.raises(ValueError, match="registered shared scope"):
        if entry == "constructor":
            ResourceManager(local, scope_ref)
        else:
            observe(setup.shared, condition_ref)
    if before is None:
        assert not setup.shared.registry.exists()
    else:
        with sqlite3.connect(setup.shared.registry) as db:
            assert tuple(db.iterdump()) == before
    assert not local.registry.exists()


def test_already_adopted_source_prediction_is_not_replayed(setup: Setup) -> None:
    _, ref, local = setup.condition(10)
    with setup.env.store.registry.transaction() as db:
        db.execute("UPDATE annotation_tasks SET state='adopted'")
    with pytest.raises(ValueError, match="unadopted"):
        register_inputs(setup.shared, ref, (ProposalFixture(),))
    assert not local.registry.exists()


def test_source_receipt_tampering_and_changed_condition_do_not_reset_state(
    setup: Setup,
) -> None:
    _, ref, local = setup.condition(10)
    register_inputs(setup.shared, ref, (ProposalFixture(),))
    changed = setup.env.save(
        read_document(local, ref, ConditionSpec).model_copy(
            update={"maximum_observations": 9}
        )
    )
    with pytest.raises(ValueError, match="immutable"):
        register_inputs(setup.shared, changed, (ProposalFixture(),))
    with setup.env.store.registry.transaction() as db:
        db.execute(
            "UPDATE annotation_predictions SET receipt=?",
            (setup.env.blob.canonical_bytes().decode(),),
        )
    with pytest.raises(ValueError, match="exact registered"):
        register_inputs(setup.shared, ref, (ProposalFixture(),))


def test_sealed_benchmark_adoption_cannot_publish_or_start_learning(
    setup: Setup,
) -> None:
    env = setup.env
    original_context, original_initial = env.context_ref, env.initial
    plan, ref, local = setup.condition(10)
    register_inputs(setup.shared, ref, (ProposalFixture(),))
    spec = read_document(local, ref, ConditionSpec)
    env.layout, env.plan, env.plan_ref = local, plan, spec.plan
    env.context = ReviewContext(
        plan=spec.plan,
        task="ball",
        manifest=env.manifest_ref,
        prediction=env.context.prediction,
    )
    env.store = RevisionStore(local)
    env.initial = env.store.initialize(env.context, env.adapter)
    env.context_ref = read_document(local, env.initial, Revision).context
    env.actor = env.new_actor("benchmark-review")
    image = env.page((1,))
    env.apply(
        BallEdits(
            operations=(env.replace(1, image, presence="absent"),), images=(image,)
        )
    )
    adoption = env.adapter.prepare_adoption(
        local,
        env.context,
        env.manifest,
        env.head(),
        (env.telemetry((image,)),),
        reason="synthetic isolated review",
    )
    env.store.seal(env.head(), adoption, env.adapter)
    assert env.store.current(env.context_ref, env.adapter)[1] == adoption
    assert (
        RevisionStore(setup.shared).current(original_context, env.adapter)[0]
        == original_initial
    )
    with pytest.raises(ValueError, match="cannot publish"):
        BallPublisher(local)
    # Carrying the immutable benchmark plan/adoption to the normal layout also fails.
    with pytest.raises(ValueError, match="production plan"):
        BallPublisher(setup.shared).publish(
            PublishRequest(plan=spec.plan, product="frames", adoptions=(adoption,))
        )
    completion = CampaignCompletion(
        plan=spec.plan,
        tasks=(
            TaskProducts(
                task="ball",
                products=(
                    ProductOutcome(
                        product="frames",
                        status="not_applicable",
                        publication=None,
                        reason="synthetic evidence",
                    ),
                ),
            ),
        ),
    )
    with pytest.raises(ValueError, match="production plan"):
        check_completion(setup.shared, completion)
    with pytest.raises(ValueError, match="model adoption"):
        ModelRegistry(local)
    assert not (setup.shared.repository / "data/datasets/ball_detection").exists()
