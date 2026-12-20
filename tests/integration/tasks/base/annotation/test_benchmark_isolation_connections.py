from __future__ import annotations

import sqlite3

import pytest

from src.tasks.base.annotation.artifacts import (
    read_document,
)
from src.tasks.base.annotation.benchmarks.capture import observe
from src.tasks.base.annotation.benchmarks.contracts import (
    ConditionSpec,
)
from src.tasks.base.annotation.collection.service import Collection
from src.tasks.base.annotation.plan import (
    require_execution_layout,
)
from src.tasks.base.annotation.predictions import Predictions
from src.tasks.base.annotation.resources import (
    ResourceManager,
)
from tests.support.annotation_benchmarks import sample
from tests.support.tasks.annotation_resources import (
    no_hardware_telemetry as no_hardware_telemetry,
)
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
