from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from src.tennis_scene.pipeline.contracts import (
    ComponentIO,
)
from src.tennis_scene.pipeline.runtime.execution_plan import (
    ComponentNode,
    ExecutionPlan,
)
from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_export import export_scene
from src.tennis_scene.pipeline.storage.scene_index import indexed_scene_path
from src.tennis_scene.schema import SceneResult
from src.utils.io import json_value
from tests.support.tennis_scene.annotations import with_fixture_ball_events
from tests.support.tennis_scene.execution_plan import (
    Assembler,
    Request,
    clip,
)
from tests.unit.tennis_scene.conftest import v2_scene as v2_scene


@dataclass(frozen=True)
class SceneOutput:
    scene: SceneResult

    def process(self, inputs: Request) -> SceneResult:
        return self.scene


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
