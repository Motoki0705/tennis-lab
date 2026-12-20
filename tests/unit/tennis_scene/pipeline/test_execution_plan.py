"""Single-decision cache semantics and clip-local dependencies in one plan."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from src.tennis_scene.pipeline.contracts import (
    InputPort,
)
from src.tennis_scene.pipeline.runtime.execution_plan import (
    ExecutionPlan,
    NodeKey,
)
from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
from tests.support.tennis_scene.execution_plan import (
    clip,
)
from tests.support.tennis_scene.pipeline.execution_plan_fixtures import (
    model,
    recording_store,
)


def test_scheduling_barriers_span_clips_without_changing_inputs_targets_or_cache(tmp_path: Path) -> None:
    entries = []
    for name in ('a', 'b'):
        entry = clip(tmp_path, name)
        first, second, separate = entry.nodes
        entries.append(replace(entry, nodes=(first, second, replace(separate, after_components=('first',)))))
    plan = ExecutionPlan(entries)
    assert plan.target_nodes([('a', 'separate')]) == {('a', 'separate')}
    executor = PlanExecutor(plan)
    executor.run(targets=[('a', 'separate')])
    assert tuple(plan.references) == (('a', 'separate'),)
    executor.run()
    order = tuple(plan.references)
    assert max(order.index((name, 'first')) for name in ('a', 'b')) < order.index(('b', 'separate'))
    without_barriers = [replace(entry, nodes=tuple(replace(node, after_components=()) for node in entry.nodes)) for entry in entries]
    cached = ExecutionPlan(without_barriers)
    PlanExecutor(cached).run()
    assert set(cached.statuses.values()) == {'cached'}


def test_scheduling_cycle_is_rejected_before_model_loading(tmp_path: Path) -> None:
    entry = clip(tmp_path)
    first, second, separate = entry.nodes
    nodes = (replace(first, after_components=('separate',)), second,
             replace(separate, after_components=('first',)))
    with pytest.raises(ValueError, match='Cyclic component graph'):
        ExecutionPlan([replace(entry, nodes=nodes)])


def test_stage_barrier_cycles_are_rejected_even_when_artifact_graph_is_acyclic(tmp_path: Path) -> None:
    spec = clip(tmp_path)
    first, second, separate = spec.nodes
    second = replace(second, io=replace(second.io, output_schema='later', after_all_inputs=('previous',)))
    separate = replace(separate, io=replace(separate.io, inputs={'previous': InputPort('later')}),
        bindings={'previous': 'second'})
    with pytest.raises(ValueError, match='Cyclic component graph'):
        ExecutionPlan([replace(spec, nodes=(first, second, separate))])


@pytest.mark.parametrize("key", [("missing", "first"), ("a", "missing")])
def test_unknown_execute_key_keeps_the_explicit_readiness_error(tmp_path: Path, key: NodeKey) -> None:
    spec = clip(tmp_path)
    executor = PlanExecutor(ExecutionPlan([spec]))
    with pytest.raises(ValueError, match="outside the execution plan"):
        executor.execute(key)
    assert not executor.plan.references
    assert all(model(node).calls == 0 for node in spec.nodes)


def test_policy_cannot_select_unready_node(tmp_path: Path) -> None:
    spec = clip(tmp_path)
    executor = PlanExecutor(ExecutionPlan([spec]), select_ready=lambda _: ("a", "second"))
    with pytest.raises(ValueError, match="not ready"):
        executor.run()
    assert not recording_store(spec).lookups and all(model(node).calls == 0 for node in spec.nodes)


@pytest.mark.parametrize("invalid,match", [
    ("duplicate_clip", "Duplicate clip"),
    ("shared_store", "separate clip stores"),
    ("wrong_context", "source clip disagrees"),
    ("foreign_producer", "Missing producer"),
    ("cycle", "Cyclic"),
    ("unknown_target", "Unknown component target"),
])
def test_invalid_plan_is_rejected_before_execution(tmp_path: Path, invalid: str, match: str) -> None:
    a, b = clip(tmp_path, "a"), clip(tmp_path, "b")
    if invalid == "duplicate_clip":
        b = replace(b, clip_id="a")
    elif invalid == "shared_store":
        b = replace(b, store=a.store)
    elif invalid == "wrong_context":
        b = replace(b, nodes=a.nodes)
    elif invalid == "foreign_producer":
        b = replace(b, nodes=b.nodes[1:])  # a.first cannot satisfy b.second.
    elif invalid == "cycle":
        b = replace(b, nodes=(replace(b.nodes[1], bindings={"previous": "second"}),))
    else:
        b = replace(b, targets=("missing",))
    with pytest.raises(ValueError, match=match):
        ExecutionPlan([a, b])
    assert not recording_store(a).lookups and all(model(node).calls == 0 for node in a.nodes)
