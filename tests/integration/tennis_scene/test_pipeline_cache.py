"""Current FP32 cache reuse and rejection of outdated component schemas."""

from __future__ import annotations

import json
import tarfile
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from src.tennis_scene.pipeline.components.ball.ball_detection import BallDetectionModule
from src.tennis_scene.pipeline.components.court.court_kp import CourtKPModule
from src.tennis_scene.pipeline.components.people.identity import PlayerAssociationModule
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionModule,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonAppearanceFeaturesModule,
    PersonPoseFeaturesModule,
)
from src.tennis_scene.pipeline.components.people.person_tracking import (
    PersonTrackingModule,
)
from src.tennis_scene.pipeline.components.people.player_selection import (
    PlayerSelectionModule,
)
from src.tennis_scene.pipeline.components.people.pose_estimation import (
    PoseEstimationModule,
)
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.orchestration.clip_inputs import (
    resolve_dataset_clip,
    select_dataset_clips,
)
from src.tennis_scene.pipeline.orchestration.dataset_publication import (
    completed_annotation,
    publish_annotation,
)
from src.tennis_scene.pipeline.orchestration.orchestrator import TennisSceneOrchestrator
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.source_identity import source_digests
from src.tennis_scene.pipeline.recipes.assets import enabled_model_assets
from src.tennis_scene.pipeline.recipes.standard import standard_definition
from src.tennis_scene.pipeline.runtime.runner import ComponentRunner
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipStore
from src.tennis_scene.pipeline.storage.codec import restore_type
from src.tennis_scene.pipeline.storage.scene_index import (
    SCENE_INDEX_SCHEMA,
    SCENE_INDEX_VERSION,
)
from src.utils.configuration import PathRole
from src.utils.io import write_json_atomic
from src.utils.paths import PROJECT_ROOT
from tests.support.tennis_scene.video_dataset import add_clip
from tests.unit.tennis_scene.pipeline.test_auto_pipeline import (
    TrackIdentities,
    camera_stages,
    inputs,
    materialize_assets,
    patch_video_probe,
    runtime,
)

_BASELINE_STORE = Path(__file__).with_name("fixtures") / "main_fp32_cache.tar.gz"
_CAMERAS = ("cam0", "cam1", "cam2")
_CAMERA_STAGES = (CourtKPModule, BallDetectionModule, PersonDetectionModule,
                  PersonTrackingModule, PlayerSelectionModule, PoseEstimationModule)


def test_current_fp32_cache_is_reused_in_execute_and_load_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_video_probe(tmp_path, monkeypatch)
    dataset = tmp_path / "match_001"
    add_clip(dataset, "match_001/clip_000")
    record, = select_dataset_clips(dataset)
    bound = resolve_dataset_clip(dataset, record)
    cfg = runtime(tmp_path, overrides=("device=cuda",))
    materialize_assets(enabled_model_assets(cfg).values(), tmp_path, court=cfg.court_kp)
    results = camera_stages(*inputs())
    association = TrackIdentities(_CAMERAS)

    def process(component: Any, request: Any, models: Any) -> Any:
        value = results[f"{component.io.name}/{request.video.camera_id}"].result
        if isinstance(component, PersonPoseFeaturesModule):
            return replace(value, model_identity=models.identity('pose'),
                           preprocessing_identity=document_digest(component.cache_identity()))
        if isinstance(component, PersonAppearanceFeaturesModule):
            return replace(value, encoder_identity=models.identity('encoder'),
                           preprocessing_identity=document_digest(component.preprocessing_settings()))
        return value

    stage_types = (*_CAMERA_STAGES, PersonPoseFeaturesModule, PersonAppearanceFeaturesModule)
    for stage in stage_types:
        if stage is PersonTrackingModule:
            monkeypatch.setattr(stage, "process", lambda component, request: results[f"{component.io.name}/{request.video.camera_id}"].result)
        else:
            monkeypatch.setattr(stage, "process_with_models", process)
    monkeypatch.setattr(PlayerAssociationModule, "process_with_models", lambda _, request, models: association.process(request))
    store_root = bound.scene_dir
    pipeline = TennisSceneOrchestrator(cfg)
    publication = pipeline.publication_identity()
    assert publication["code_sha256"] == document_digest(source_digests(PROJECT_ROOT / "src"))
    scene = pipeline.run(bound.video_paths, video_role=PathRole.DATA, camera_ids=bound.camera_ids,
                         store_root=store_root, clip_id=record.clip_id)
    assert pipeline.last_runner is not None
    assert set(pipeline.last_runner.statuses.values()) == {"executed"}
    marker = publish_annotation(bound, scene, pipeline_config_yaml="device: cuda\n",
                                publication_identity=publication, expected_scene=pipeline.completed_scene_export())
    config_path = bound.scene_dir / json.loads(marker.read_bytes())["pipeline_config"]
    assert json.loads(config_path.read_bytes()) == {
        "schema": "tennis_scene.pipeline_config", "schema_version": 1, "path_roots": ["match"],
        "settings": {"device": "cuda"},
    }
    assert scene.metadata["video_paths"] == [f"clips/clip_000/media/{camera}.mp4" for camera in _CAMERAS]
    store = pipeline.last_store
    assert store is not None
    published_refs = store.references()
    for ref in published_refs.values():
        descriptor = (store_root / ref.path).read_text()
        assert str(tmp_path) not in descriptor
    detection = store.descriptor(published_refs["person_detection/cam0"])
    checkpoint = detection["identity"]["settings"]["models"]["detector"]["assets"]["checkpoint"]
    assert checkpoint["path"] == cfg.people.dino_checkpoint.name
    assert checkpoint["sha256"] == sha256(cfg.people.dino_checkpoint.read_bytes()).hexdigest()

    def no_prediction(*args: Any, **kwargs: Any) -> None:
        pytest.fail("FP32 is expected to reuse the artifacts from disk")

    for loaded_stage in (*stage_types, PlayerAssociationModule):
        monkeypatch.setattr(loaded_stage, "process" if loaded_stage is PersonTrackingModule else "process_with_models", no_prediction)

    for explicit in ((), _precision("fp32")):
        cfg = runtime(tmp_path, overrides=("device=cuda", *explicit))
        pipeline = TennisSceneOrchestrator(cfg)
        observed_publication = pipeline.publication_identity()
        assert observed_publication == publication
        assert completed_annotation(bound, observed_publication, overwrite=False) == marker
        for source, status in (("execute", "cached"), ("load", "loaded")):
            pipeline.config = replace(cfg, cache_source=source)
            pipeline.run(bound.video_paths, video_role=PathRole.DATA, camera_ids=bound.camera_ids,
                         store_root=store_root, clip_id=record.clip_id)
            assert pipeline.last_runner is not None
            assert set(pipeline.last_runner.statuses.values()) == {status}
            assert pipeline.last_runner.references == published_refs

    assert pipeline.last_runner is not None
    clip = pipeline.last_runner.nodes["person_detection/cam0"].context.source
    affected = ("person_detection/cam0", "person_pose_features/cam0")
    keys = {name: {published_refs[name].execution_key} for name in affected}
    for precision in ("bf16", "fp16"):
        cfg = runtime(tmp_path, overrides=("device=cuda", *_precision(precision)))
        mixed = TennisSceneOrchestrator(cfg)
        assert mixed.publication_identity() != publication
        plan = ComponentRunner(standard_definition(cfg, clip, code_identity=mixed.code_identity), store).plan
        plan.references.update({(clip.clip_id, name): ref for name, ref in published_refs.items()})
        for name in affected:
            decision = plan.decide((clip.clip_id, name))
            assert decision.action == "execute"
            keys[name].add(document_digest(decision.identity))
    assert all(len(values) == 3 for values in keys.values())


def _precision(precision: str) -> tuple[str, ...]:
    return tuple(f"people_models.runtime.{model}.precision={precision}" for model in ("dino_detector", "vitpose"))


@pytest.mark.parametrize("name,old_version,new_version", [
    ("person_tracking/cam0", 5, 7), ("player_selection/cam0", 2, 3),
])
def test_pre_runtime_cache_requires_schema_regeneration(
    tmp_path: Path, name: str, old_version: int, new_version: int,
) -> None:
    with tarfile.open(_BASELINE_STORE) as bundle:
        bundle.extractall(tmp_path, filter="data")
    directory = tmp_path / "store"
    index_path = directory / "scene.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="source/schema mismatch"):
        ClipStore(directory, index["source"])
    write_json_atomic(index_path, {
        **index, "schema": SCENE_INDEX_SCHEMA, "schema_version": SCENE_INDEX_VERSION,
    })
    store = ClipStore(directory, index["source"])
    source = restore_type(index["source"], ClipSource)
    cfg = runtime(tmp_path)
    materialize_assets(enabled_model_assets(cfg).values(), tmp_path, court=cfg.court_kp)
    nodes = standard_definition(cfg, source, code_identity="current-runtime")
    node = next(n for n in nodes if n.name == name)
    assert node.io.version == new_version
    assert store.references()[name].version == old_version
    plan = ComponentRunner(nodes, store).plan
    plan.references.update({(source.clip_id, key): ref for key, ref in store.references().items()})
    # Hold new feature dependencies fixed to isolate refusal of the legacy
    # tracking output. These references are never loaded or published.
    for dependency in plan.dependencies[(source.clip_id, name)].values():
        producer = plan.nodes[dependency]
        plan.references.setdefault(dependency, ArtifactRef('d' * 64, 'not-loaded.json', 'e' * 64,
            producer.io.output_schema, producer.io.version, 'f' * 64))
    assert plan.decide((source.clip_id, name)).action == "execute"
    load_nodes = [replace(n, source="load") for n in nodes]
    load = ComponentRunner(load_nodes, store).plan
    load.references.update(plan.references)
    with pytest.raises(ValueError, match="contract mismatch"):
        load.decide((source.clip_id, name))
