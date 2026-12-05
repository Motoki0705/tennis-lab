"""Declared execution, immutable publication and memory/disk input equivalence."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from io import BufferedReader
from pathlib import Path
from typing import Any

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
from src.tennis_scene.pipeline.runtime.batching import BatchMemoryLimit, WorkingMemory
from src.tennis_scene.pipeline.runtime.execution_plan import (
    ClipExecution,
    ComponentNode,
    ExecutionPlan,
)
from src.tennis_scene.pipeline.runtime.runner import ComponentRunner
from src.tennis_scene.pipeline.storage import codec, scene_index
from src.tennis_scene.pipeline.storage.clip_store import ClipStore, ClipStoreCache
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_export import export_scene
from src.tennis_scene.pipeline.storage.scene_index import indexed_scene_path
from src.tennis_scene.schema import SceneResult
from src.utils.io import write_json_atomic


@dataclass(frozen=True)
class Values:
    numbers: NDArray[np.float32]
    camera_ids: tuple[str, ...]


@dataclass(frozen=True)
class Input:
    previous: Values | None


@dataclass(frozen=True)
class Assembler:
    version: int = 1

    def assemble(self, context: AssemblyContext, artifacts: Any) -> Input:
        return Input(artifacts.get("previous"))


class Model:
    def __init__(self, *, downstream: bool = False) -> None:
        self.calls = 0
        self.io = ComponentIO("values", Input, Values, {"previous": InputPort("values")} if downstream else {}, "values")

    def process(self, inputs: Input) -> Values:
        self.calls += 1
        numbers = np.arange(4, dtype=np.float32) if inputs.previous is None else inputs.previous.numbers * 2
        return Values(numbers, ("cam0", "cam1"))


def context(tmp_path: Path) -> AssemblyContext:
    return AssemblyContext(ClipSource("clip", (SourceVideo("cam0", tmp_path / "cam0.mp4", "media_hash", 4, 30., 640, 480),)))


def node(name: str, model: Model, ctx: AssemblyContext, dependency: str | None = None) -> ComponentNode:
    return ComponentNode(name, model, model.io, Assembler(), {} if dependency is None else {"previous": dependency}, ctx, {}, "implementation1")


def test_export_scene_rejects_a_reference_with_another_schema(tmp_path: Path, v2_scene: SceneResult) -> None:
    store = ClipStore(tmp_path / "store", {"clip": "clip"})
    candidate = store.publish("candidate", v2_scene, ArtifactCodec(SceneResult), schema="other_schema", version=2,
                              identity={"fixture": "candidate"}, dependencies={}, provenance={})
    index_before = store.index_path.read_bytes()

    with pytest.raises(ValueError, match="SceneResult v2 requires a scene_result v2 artifact"):
        export_scene(store, v2_scene, candidate, node="candidate")

    assert store.index_path.read_bytes() == index_before
    assert not (store.root / "exports").exists()


def test_restart_and_memory_have_identical_typed_inputs_and_skip_models(tmp_path: Path) -> None:
    first, second = Model(), Model(downstream=True)
    nodes = [node("first", first, context(tmp_path)), node("second", second, context(tmp_path), "first")]
    store = ClipStore(tmp_path / "store", {"clip": "clip"})
    run = ComponentRunner(nodes, store)
    run.run()
    np.testing.assert_array_equal(run.output("second").numbers, np.arange(4) * 2)
    assert not run.output("second").numbers.flags.writeable
    second_run = ComponentRunner([replace(n, source="load") for n in nodes], ClipStore(store.root, {"clip": "clip"}, memory_entries=0))
    second_run.run()
    assert second_run.output("second").camera_ids == ("cam0", "cam1")
    np.testing.assert_array_equal(second_run.output("second").numbers, run.output("second").numbers)
    assert first.calls == second.calls == 1
    assert set(second_run.statuses.values()) == {"loaded"}


def test_changes_recompute_only_descendants(tmp_path: Path) -> None:
    first, second, separate = Model(), Model(downstream=True), Model()
    ctx = context(tmp_path)
    nodes = [node("first", first, ctx), node("second", second, ctx, "first"), node("separate", separate, ctx)]
    store = ClipStore(tmp_path / "store", {"clip": "clip"})
    ComponentRunner(nodes, store).run()
    changed = [replace(nodes[0], settings={"weight": "new"}), *nodes[1:]]
    run = ComponentRunner(changed, store)
    run.run()
    assert (first.calls, second.calls, separate.calls) == (2, 2, 1)
    assert run.statuses["separate"] == "cached"


def test_loaded_dependency_cannot_silently_change(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    nodes = [node("first", Model(), ctx), node("second", Model(downstream=True), ctx, "first")]
    store = ClipStore(tmp_path / "store", {"clip": "clip"})
    ComponentRunner(nodes, store).run()
    with pytest.raises(ValueError, match="dependencies changed"):
        ComponentRunner([replace(nodes[0], settings={"revision": 2}), replace(nodes[1], source="load")], store).run()


@pytest.mark.parametrize(
    "identity_change",
    [
        pytest.param({"implementation": "implementation2"}, id="implementation"),
        pytest.param({"settings": {"model": "other"}}, id="model-settings"),
    ],
)
def test_load_rejects_changed_component_identity(
    tmp_path: Path,
    identity_change: dict[str, Any],
) -> None:
    ctx = context(tmp_path)
    store = ClipStore(tmp_path / "store", {"clip": ctx.source.clip_id})
    first = replace(node("first", Model(), ctx), settings={"model": "original"})
    reference = ComponentRunner((first,), store).run()[first.name]

    first = replace(first, source="load")
    spec = ClipExecution(ctx.source.clip_id, (first,), store)
    key = (spec.clip_id, first.name)
    unchanged = ExecutionPlan([spec]).decide(key)
    assert unchanged.action == "load"
    assert unchanged.reference == reference

    changed = replace(first, **identity_change)
    load_plan = ExecutionPlan([replace(spec, nodes=(changed,))])
    with pytest.raises(ValueError, match="Loaded component identity changed: first"):
        load_plan.decide(key)


def test_missing_and_incompatible_inputs_are_rejected_before_execution(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    model = Model(downstream=True)
    store = ClipStore(tmp_path / "store", {"clip": "clip"})
    with pytest.raises(ValueError, match="Missing producer"):
        ComponentRunner([node("second", model, ctx, "missing")], store)
    wrong = replace(node("first", Model(), ctx), io=ComponentIO("wrong", Input, Values, {}, "other"))
    with pytest.raises(ValueError, match="Incompatible"):
        ComponentRunner([wrong, node("second", model, ctx, "first")], store)
    assert model.calls == 0


def test_failed_publish_does_not_replace_index_and_corruption_is_rejected(tmp_path: Path) -> None:
    store = ClipStore(tmp_path / "store", {"clip": "clip"})
    codec = ArtifactCodec(Values)
    ref = store.publish("first", Values(np.zeros(2, np.float32), ("cam0",)), codec,
        schema="values", version=1, identity={"version": 1}, dependencies={}, provenance={"origin": "test"})
    with pytest.raises(TypeError, match="Object arrays"):
        store.publish("first", Values(np.array([object()], dtype=object), ("cam0",)), codec,
            schema="values", version=1, identity={"version": 2}, dependencies={}, provenance={"origin": "test"})
    assert store.active("first") == ref
    assert not list((store.root / "components/first").glob(".writing-*"))
    (store.root / ref.path).parent.joinpath("array_0000.npy").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        store.load(ref, codec)


def test_source_mismatch_cannot_reuse_another_clip(tmp_path: Path) -> None:
    ClipStore(tmp_path, {"clip": "a"})
    with pytest.raises(ValueError, match="source/schema"):
        ClipStore(tmp_path, {"clip": "b"})


def test_component_descriptor_and_array_consume_verified_open_content(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ClipStore(tmp_path / "store", {"clip": "clip"}, memory_entries=0)
    artifact_codec = ArtifactCodec(Values)
    expected = np.asfortranarray(np.arange(6, dtype=np.float32).reshape(2, 3))
    reference = store.publish(
        "first",
        Values(expected, ("cam0",)),
        artifact_codec,
        schema="values",
        version=1,
        identity={"fixture": "first"},
        dependencies={},
        provenance={"origin": "test"},
    )
    descriptor = store.root / reference.path
    replacement_descriptor = tmp_path / "changed.json"
    replacement_descriptor.write_text('{"changed": true}', encoding="utf-8")
    replacement_array = tmp_path / "changed.npy"
    np.save(replacement_array, np.full_like(expected, -1), allow_pickle=False)
    descriptor_hash = scene_index.sha256
    array_hash = codec.file_digest

    def replace_descriptor(content: bytes) -> Any:
        digest = descriptor_hash(content)
        replacement_descriptor.replace(descriptor)
        return digest

    def replace_array(stream: BufferedReader, algorithm: str) -> Any:
        digest = array_hash(stream, algorithm)
        replacement_array.replace(Path(stream.name))
        return digest

    monkeypatch.setattr(scene_index, "sha256", replace_descriptor)
    monkeypatch.setattr(codec, "file_digest", replace_array)
    actual = store.load(reference, artifact_codec).numbers

    assert not replacement_descriptor.exists()
    assert not replacement_array.exists()
    assert isinstance(actual, np.memmap)
    assert actual.flags.f_contiguous
    np.testing.assert_array_equal(actual, expected)


def test_byte_cache_is_shared_and_load_preflights_mapped_arrays(tmp_path: Path) -> None:
    cache = ClipStoreCache(3200)
    codec = ArtifactCodec(Values)
    stores = [ClipStore(tmp_path / str(i), {"clip": i}, shared_cache=cache) for i in range(5)]
    refs = [store.publish("first", Values(np.full(512, i, np.float32), ("cam0",)), codec,
            schema="values", version=1, identity={}, dependencies={}, provenance={"origin": "test"})
            for i, store in enumerate(stores)]
    for i, (store, reference) in enumerate(zip(stores, refs, strict=True)):
        np.testing.assert_array_equal(store.load(reference, codec).numbers, np.full(512, i))
    for store, reference in zip(stores[:-1], refs[:-1], strict=True):
        assert cache.get((store.root, reference.artifact_id)) is None
    assert 2048 <= cache.peak_bytes <= 3200
    with pytest.raises(BatchMemoryLimit, match="max_working_bytes"):
        stores[0].load(refs[0], codec, reserve=WorkingMemory(1024).reserve)
    np.testing.assert_array_equal(stores[0].load(refs[0], codec).numbers, np.zeros(512))
    assert cache.get((stores[-1].root, refs[-1].artifact_id)) is None

    store, ref = stores[0], refs[0]
    cached = cache.get((store.root, ref.artifact_id))
    assert cached is not None and store.load(ref, codec) is cached
    array = (store.root / ref.path).parent / "array_0000.npy"
    original = array.read_bytes()
    corrupt_value = np.float32(89).tobytes()
    with array.open("r+b") as stream:
        stream.seek(-len(corrupt_value), 2)
        stream.write(corrupt_value)
    assert array.stat().st_size == len(original)
    with pytest.raises(ValueError, match="array checksum mismatch"):
        store.load(ref, codec)

    repaired = array.with_suffix(".repaired.npy")
    repaired.write_bytes(original)
    repaired.replace(array)
    actual = store.load(ref, codec)
    assert actual is not cached
    np.testing.assert_array_equal(actual.numbers, np.zeros(512))


def test_replacing_implementation_uses_same_io_and_invalidates_its_outputs(tmp_path: Path) -> None:
    class ChangedModel(Model):
        def process(self, inputs: Input) -> Values:
            self.calls += 1
            return Values(np.arange(4, dtype=np.float32) + 10, ("cam0", "cam1"))
    old, new, downstream = Model(), ChangedModel(), Model(downstream=True)
    ctx = context(tmp_path)
    store = ClipStore(tmp_path / "store", {"clip": "clip"})
    original = [node("first", old, ctx), node("second", downstream, ctx, "first")]
    ComponentRunner(original, store).run()
    replaced = [node("first", new, ctx), original[1]]
    runner = ComponentRunner(replaced, store)
    runner.run()
    np.testing.assert_array_equal(runner.output("second").numbers, (np.arange(4) + 10) * 2)
    assert old.calls == new.calls == 1 and downstream.calls == 2


def test_upstream_replacement_invalidates_scene_export_and_legacy_stale_index(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    nodes = [node("first", Model(), ctx), node("second", Model(downstream=True), ctx, "first")]
    store = ClipStore(tmp_path / "store", {"clip": "clip"})
    runner = ComponentRunner(nodes, store)
    runner.run()
    export = store.root / "exports" / "fixture"
    export.mkdir(parents=True)
    scene = export / "scene.npz"
    metadata = export / "scene.metadata.json"
    scene.write_bytes(b"scene fixture")
    metadata.write_text("{}")
    store.record_export("scene", {"scene": scene, "metadata": metadata},
                        {"second": runner.references["second"]})
    assert indexed_scene_path(store.index_path) == scene
    old_export = json.loads(store.index_path.read_text())["exports"]["scene"]

    ComponentRunner([replace(nodes[0], settings={"revision": 2})], store).run()

    current = json.loads(store.index_path.read_text())
    assert current["exports"] == {}
    with pytest.raises(ValueError, match="no completed scene export"):
        indexed_scene_path(store.index_path)
    with pytest.raises(ValueError, match="superseded"):
        store.record_export("scene", {"scene": scene, "metadata": metadata},
                            {"second": runner.references["second"]})

    # Read old indexes defensively too: an export may have been left published
    # before invalidation-on-publish existed, even when its direct scene ref remains.
    current["exports"]["scene"] = old_export
    write_json_atomic(store.index_path, current)
    with pytest.raises(ValueError, match="superseded"):
        indexed_scene_path(store.index_path)
