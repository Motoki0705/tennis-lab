"""Single-decision cache semantics and clip-local dependencies in one plan."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.pipeline.contracts import (
    AssemblyContext,
    ClipSource,
    ComponentIO,
    InputPort,
    SourceVideo,
)
from src.tennis_scene.pipeline.runtime.execution_plan import (
    ClipExecution,
    ComponentNode,
    ExecutionPlan,
    NodeKey,
)
from src.tennis_scene.pipeline.runtime.inference_runtime import (
    InferenceComponent,
    ModelBorrower,
    ModelSpec,
)
from src.tennis_scene.pipeline.runtime.runner import ComponentRunner, PlanExecutor
from src.tennis_scene.pipeline.storage.clip_store import (
    ArtifactReader,
    ArtifactRef,
    ClipStore,
)
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_export import export_scene
from src.tennis_scene.pipeline.storage.scene_index import indexed_scene_path
from src.tennis_scene.schema import SceneResult
from src.utils.io import json_value
from tests.support.tennis_scene.annotations import with_fixture_ball_events

OutputT = TypeVar("OutputT")


@dataclass(frozen=True)
class Reading:
    clip_id: str
    values: NDArray[np.float32]


@dataclass(frozen=True)
class Request:
    clip_id: str
    previous: Reading | None


@dataclass(frozen=True)
class Assembler:
    version: int = 1

    def assemble(self, context: AssemblyContext, artifacts: Mapping[str, Any]) -> Request:
        return Request(context.source.clip_id, artifacts.get("previous"))


class Model(InferenceComponent[Request, Reading]):
    def __init__(self, offset: float, *, downstream: bool = False) -> None:
        self.calls = 0
        self.offset = offset
        self.io = ComponentIO("reading", Request, Reading, {"previous": InputPort("reading")} if downstream else {}, "reading")

    def process(self, inputs: Request) -> Reading:
        self.calls += 1
        if inputs.previous is None:
            values = np.array([self.offset, self.offset + 3], np.float32)
        else:
            assert inputs.previous.clip_id == inputs.clip_id
            values = inputs.previous.values * 2
        return Reading(inputs.clip_id, values)

    def model_specs(self) -> Mapping[str, ModelSpec[Any]]:
        return {}

    def process_with_models(self, inputs: Request, models: ModelBorrower) -> Reading:
        return self.process(inputs)


@dataclass(frozen=True)
class SceneOutput:
    scene: SceneResult

    def process(self, inputs: Request) -> SceneResult:
        return self.scene


class RecordingStore(ClipStore):
    def __init__(self, root: Path, clip_id: str) -> None:
        super().__init__(root, {"clip_id": clip_id}, memory_entries=0)
        self.lookups: Counter[str] = Counter()
        self.loads: Counter[str] = Counter()

    def active(self, node: str) -> ArtifactRef | None:
        self.lookups[node] += 1
        return super().active(node)

    def load(self, reference: ArtifactRef, codec: ArtifactReader[OutputT], *,
             reserve: Callable[[int], None] | None = None) -> OutputT:
        self.loads[reference.artifact_id] += 1
        return super().load(reference, codec, reserve=reserve)


def recording_store(spec: ClipExecution) -> RecordingStore:
    assert isinstance(spec.store, RecordingStore)
    return spec.store


def model(node: ComponentNode) -> Model:
    assert isinstance(node.component, Model)
    return node.component


def clip(tmp_path: Path, clip_id: str = "a", offset: float = 2) -> ClipExecution:
    source = ClipSource(clip_id, (SourceVideo("cam0", tmp_path / f"{clip_id}.mp4", clip_id, 2, 30., 64, 36),))
    context = AssemblyContext(source)
    first, second, separate = Model(offset), Model(offset, downstream=True), Model(offset + 10)
    nodes = (
        ComponentNode("first", first, first.io, Assembler(), {}, context,
                      {"model": {"kind": "convnext"}, "preprocessing": {"channels": 2}}, "test1"),
        ComponentNode("second", second, second.io, Assembler(), {"previous": "first"}, context, {}, "test1"),
        ComponentNode("separate", separate, separate.io, Assembler(), {}, context, {}, "test1"),
    )
    return ClipExecution(clip_id, nodes, RecordingStore(tmp_path / clip_id, clip_id))


@pytest.mark.parametrize(("scene_node", "version"), [
    ("event_detection", 3),
    ("scene_assembly", 2),
    ("published_scene", 2),
])
def test_finalize_clip_exports_the_declared_node(
    tmp_path: Path, v2_scene: SceneResult, scene_node: str, version: int,
) -> None:
    entry = clip(tmp_path)
    scenes = {"scene_assembly": v2_scene}
    if scene_node != "scene_assembly":
        scenes["event_detection"] = with_fixture_ball_events(v2_scene)
    if scene_node == "published_scene":
        scenes[scene_node] = replace(v2_scene, metadata={**v2_scene.metadata, "status": "declared"})
    nodes = [
        ComponentNode(
            name, SceneOutput(value), ComponentIO(name, Request, SceneResult, {}, "scene_result", value.schema_version),
            Assembler(), {}, entry.nodes[0].context, {}, "test",
        )
        for name, value in scenes.items()
    ]
    plan = ExecutionPlan([replace(entry, nodes=nodes, scene_node=scene_node)])
    executor = PlanExecutor(plan)
    executor.run()

    result, archive = executor.finalize_clip(entry.clip_id)

    assert result.schema_version == version
    reference = plan.references[(entry.clip_id, scene_node)]
    assert archive == indexed_scene_path(entry.store.index_path, required_components={scene_node: json_value(reference)})
    assert archive.parent.name == reference.artifact_id


@pytest.mark.parametrize(("scene_node", "error_type", "message"), [
    (None, ValueError, "no declared scene node"),
    ("missing", ValueError, "scene node is missing"),
    ("second", TypeError, "must produce a SceneResult"),
])
def test_finalize_clip_rejects_an_invalid_declaration(
    tmp_path: Path, scene_node: str | None, error_type: type[Exception], message: str,
) -> None:
    entry = replace(clip(tmp_path), scene_node=scene_node)
    executor = PlanExecutor(ExecutionPlan([entry]))
    executor.run()

    with pytest.raises(error_type, match=message):
        executor.finalize_clip(entry.clip_id)
    assert json.loads(entry.store.index_path.read_text())["exports"] == {}


@pytest.mark.parametrize(("declared_version", "artifact_version", "scene_version", "message"), [
    pytest.param(2, 2, 3, "SceneResult v3 requires a scene_result v3 artifact", id="v2-artifact-v3-scene"),
    pytest.param(3, 3, 2, "SceneResult v2 requires a scene_result v2 artifact", id="v3-artifact-v2-scene"),
    pytest.param(3, 2, 2, "disagrees with the declared output", id="artifact-disagrees-with-declaration"),
])
def test_finalize_clip_preserves_existing_export_on_scene_contract_mismatch(
    tmp_path: Path, v2_scene: SceneResult, declared_version: int, artifact_version: int, scene_version: int, message: str,
) -> None:
    entry = clip(tmp_path)
    store = entry.store
    scene = with_fixture_ball_events(v2_scene) if scene_version == 3 else v2_scene
    candidate = ComponentNode(
        "candidate_scene", SceneOutput(scene),
        ComponentIO("candidate_scene", Request, SceneResult, {}, "scene_result", declared_version),
        Assembler(), {}, entry.nodes[0].context, {}, "test",
    )
    plan = ExecutionPlan([replace(entry, nodes=(candidate,), scene_node=candidate.name)])
    codec = ArtifactCodec(SceneResult)
    reference = store.publish(candidate.name, scene, codec, schema="scene_result", version=artifact_version,
                              identity={"fixture": "candidate"}, dependencies={}, provenance={})
    plan.references[(entry.clip_id, candidate.name)] = reference
    previous = store.publish("previous_scene", v2_scene, codec, schema="scene_result", version=2,
                             identity={"fixture": "previous"}, dependencies={}, provenance={})
    archive = export_scene(store, v2_scene, previous, node="previous_scene")
    index_before = store.index_path.read_bytes()
    exports_before = {path: path.read_bytes() for path in (store.root / "exports").rglob("*") if path.is_file()}

    with pytest.raises(ValueError, match=message):
        PlanExecutor(plan).finalize_clip(entry.clip_id)

    assert not plan.exports
    assert store.index_path.read_bytes() == index_before
    assert indexed_scene_path(store.index_path) == archive
    assert {path: path.read_bytes() for path in (store.root / "exports").rglob("*") if path.is_file()} == exports_before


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


@pytest.mark.parametrize('ports', [('unknown',), ('previous', 'previous')])
def test_stage_barriers_require_distinct_declared_inputs(ports: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match='distinct declared input ports'):
        ComponentIO('reading', Request, Reading, {'previous': InputPort('reading')}, 'reading', after_all_inputs=ports)


def test_stage_barrier_cycles_are_rejected_even_when_artifact_graph_is_acyclic(tmp_path: Path) -> None:
    spec = clip(tmp_path)
    first, second, separate = spec.nodes
    second = replace(second, io=replace(second.io, output_schema='later', after_all_inputs=('previous',)))
    separate = replace(separate, io=replace(separate.io, inputs={'previous': InputPort('later')}),
        bindings={'previous': 'second'})
    with pytest.raises(ValueError, match='Cyclic component graph'):
        ExecutionPlan([replace(spec, nodes=(first, second, separate))])


@pytest.mark.parametrize("case,expected", [
    ("empty", ("executed", "executed", "executed")),
    ("cached", ("cached", "cached", "cached")),
    ("partial", ("cached", "executed", "executed")),
    ("overwrite", ("executed", "executed", "executed")),
    ("load", ("loaded", "loaded", "loaded")),
    ("overwrite_load", ("loaded", "loaded", "loaded")),
    ("model", ("executed", "executed", "cached")),
    ("preprocessing", ("executed", "executed", "cached")),
])
def test_each_node_is_decided_and_processed_once(tmp_path: Path, case: str, expected: tuple[str, ...]) -> None:
    spec = clip(tmp_path)
    if case != "empty":
        seed = replace(spec, targets=("first",)) if case == "partial" else spec
        PlanExecutor(ExecutionPlan([seed])).run()
    before = [model(node).calls for node in spec.nodes]
    if case in ("model", "preprocessing"):
        settings = {"model": {"kind": "x3d_csn_dpt" if case == "model" else "convnext"},
                    "preprocessing": {"channels": 5 if case == "preprocessing" else 2}}
        spec = replace(spec, nodes=(replace(spec.nodes[0], settings=settings), *spec.nodes[1:]))
    if case in ("load", "overwrite_load"):
        spec = replace(spec, nodes=tuple(replace(node, source="load") for node in spec.nodes))
    spec = replace(spec, overwrite=case in ("overwrite", "overwrite_load"))
    recording_store(spec).lookups.clear()
    recording_store(spec).loads.clear()
    plan = ExecutionPlan([spec])
    executor = PlanExecutor(plan)
    completed: list[str] = []
    executor.run(on_clip_complete=completed.append)
    executor.run(on_clip_complete=completed.append)  # Draining again must not inspect completed nodes.
    executor.execute(("a", "first"))
    assert [plan.statuses[("a", name)] for name in ("first", "second", "separate")] == list(expected)
    assert recording_store(spec).lookups == {"first": 1, "second": 1, "separate": 1}
    assert [model(node).calls - count for node, count in zip(spec.nodes, before, strict=True)] == [int(s == "executed") for s in expected]
    assert len(plan.decisions) == 3
    assert completed == ["a"]
    expected_loads = [int(expected[0] != "executed") + int(expected[1] == "executed"),
                      int(expected[1] != "executed"), int(expected[2] != "executed")]
    assert recording_store(spec).loads == {plan.references[("a", name)].artifact_id: count
                                for name, count in zip(("first", "second", "separate"), expected_loads, strict=True) if count}
    np.testing.assert_array_equal(executor.output(("a", "second")).values, [4, 10])


def test_missing_load_artifact_is_required_and_decided_once(tmp_path: Path) -> None:
    spec = clip(tmp_path)
    spec = replace(spec, nodes=tuple(replace(node, source="load") for node in spec.nodes))
    plan = ExecutionPlan([spec])
    executor = PlanExecutor(plan)
    with pytest.raises(FileNotFoundError, match="artifact missing"):
        executor.run()
    with pytest.raises(FileNotFoundError, match="artifact missing"):
        plan.decide(("a", "first"))
    assert recording_store(spec).lookups == {"first": 1} and not recording_store(spec).loads
    assert all(model(node).calls == 0 for node in spec.nodes)


def test_single_clip_api_keeps_references_and_never_reexecutes_completed_targets(tmp_path: Path) -> None:
    spec = clip(tmp_path)
    runner = ComponentRunner(spec.nodes, spec.store, overwrite=True)
    references = runner.run(targets=["first"])
    first = references["first"]
    runner.run(targets=["second"])
    assert references is runner.references
    assert references["first"] == first and set(references) == {"first", "second"}
    assert [model(node).calls for node in spec.nodes] == [1, 1, 0]
    assert recording_store(spec).lookups == {"first": 1, "second": 1}


@pytest.mark.parametrize("initial_targets", [None, [("a", "second"), ("a", "separate")]])
def test_failed_completion_is_recorded_once_and_does_not_block_other_clip(
    tmp_path: Path, initial_targets: list[NodeKey] | None,
) -> None:
    clips = [clip(tmp_path, "a"), clip(tmp_path, "b", 7)]
    plan = ExecutionPlan(clips)
    executor = PlanExecutor(plan)
    calls: list[str] = []
    failure = ValueError("clip inputs changed before publication")

    def publish(clip_id: str) -> None:
        calls.append(clip_id)
        if clip_id == "a":
            raise failure

    with pytest.raises(ValueError, match="inputs changed") as caught:
        executor.run(targets=initial_targets, on_clip_complete=publish)
    assert caught.value is failure
    # This call used to retry A during the initial all-clip notification scan,
    # so B's independent nodes could never execute.
    executor.run(targets=[("b", "second"), ("b", "separate")], on_clip_complete=publish)
    executor.run(on_clip_complete=publish)
    assert calls == ["a", "b"]
    assert executor.completion_attempts == {"a", "b"}
    assert executor.completion_results["a"].status == "failed"
    assert executor.completion_results["a"].error_type == "ValueError"
    assert executor.completion_results["a"].error == str(failure)
    assert executor.completion_results["b"].status == "succeeded"
    assert executor.completion_results["b"].error is None
    assert plan.clip_complete("a") and plan.clip_complete("b")
    assert set(plan.statuses.values()) == {"executed"}
    assert all(model(node).calls == 1 for spec in clips for node in spec.nodes)


@pytest.mark.parametrize("source", ["execute", "load"])
def test_corrupt_cached_or_loaded_artifact_fails_without_recalculation(tmp_path: Path, source: str) -> None:
    spec = clip(tmp_path)
    seed = ExecutionPlan([spec])
    PlanExecutor(seed).run()
    first = seed.references[("a", "first")]
    (spec.store.root / first.path).parent.joinpath("array_0000.npy").write_bytes(b"corrupt")
    spec = replace(spec, nodes=tuple(replace(node, source=source) for node in spec.nodes))
    recording_store(spec).lookups.clear()
    plan = ExecutionPlan([spec])
    executor = PlanExecutor(plan)
    with pytest.raises(ValueError, match="checksum"):
        executor.run()
    with pytest.raises(ValueError, match="not ready"):
        executor.execute(("a", "first"))
    assert recording_store(spec).lookups == {"first": 1}
    assert [model(node).calls for node in spec.nodes] == [1, 1, 1]
    assert plan.statuses == {("a", "first"): "failed"} and not plan.references


@pytest.mark.parametrize("grouped", [False, True])
def test_two_clips_keep_stores_and_dependencies_separate_under_ready_policy(tmp_path: Path, grouped: bool) -> None:
    clips = [clip(tmp_path, "a", 2), clip(tmp_path, "b", 7)]
    plan = ExecutionPlan(clips)
    selected: list[NodeKey] = []
    priorities = {"first": 0, "second": 1, "separate": 2}

    def choose(ready: tuple[NodeKey, ...]) -> NodeKey:
        key = min(ready, key=lambda k: (priorities[k[1]], k[0])) if grouped else ready[0]
        selected.append(key)
        return key

    executor = PlanExecutor(plan, select_ready=choose)
    executor.run()
    expected = ([(c, n) for n in ("first", "second", "separate") for c in ("a", "b")] if grouped else
                [(c, n) for c in ("a", "b") for n in ("first", "second", "separate")])
    assert selected == expected
    for spec, values in zip(clips, ([4, 10], [14, 20]), strict=True):
        output = executor.output((spec.clip_id, "second"))
        assert output.clip_id == spec.clip_id
        np.testing.assert_array_equal(output.values, values)
        reference = plan.references[(spec.clip_id, "second")]
        assert spec.store.descriptor(reference)["dependencies"] == {"previous": json_value(plan.references[(spec.clip_id, "first")])}
        assert recording_store(spec).lookups == {"first": 1, "second": 1, "separate": 1}
    assert plan.references[("a", "first")] != plan.references[("b", "first")]
    for spec in clips:
        recording_store(spec).lookups.clear()
    reordered = ExecutionPlan(list(reversed(clips)))
    PlanExecutor(reordered).run()
    assert reordered.references == plan.references
    assert set(reordered.statuses.values()) == {"cached"}
    assert all(model(node).calls == 1 for spec in clips for node in spec.nodes)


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
