"""Both existing entries share plans, immutable exports and dataset publication."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from src.tennis_scene.generate_dataset.pseudo_annotation import (
    generate_pseudo_annotations,
)
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionModule,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonPoseFeaturesModule,
)
from src.tennis_scene.pipeline.contracts import AssemblyContext, ComponentIO
from src.tennis_scene.pipeline.orchestration.clip_inputs import (
    resolve_dataset_clip,
    select_dataset_clips,
)
from src.tennis_scene.pipeline.orchestration.dataset_publication import (
    completed_annotation,
    publish_annotation,
)
from src.tennis_scene.pipeline.orchestration.orchestrator import TennisSceneOrchestrator
from src.tennis_scene.pipeline.orchestration.video_batch import run_video_batch
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.recipes.assets import (
    enabled_model_assets,
    standard_model_components,
)
from src.tennis_scene.pipeline.recipes.standard import standard_definition
from src.tennis_scene.pipeline.runtime.execution_plan import (
    ClipExecution,
    ComponentNode,
    ExecutionPlan,
)
from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.scene_index import annotation_scene_path
from src.tennis_scene.schema import SceneResult
from src.utils.configuration import PathRole
from src.utils.inference_recording import InferenceRecorder
from src.utils.io import json_value
from src.utils.video.reader import OpenCVVideoFrameReader, probe_video_decoder
from tests.support.tennis_scene.pipeline.auto_pipeline import (
    materialize_assets,
    runtime,
    setup_pipeline,
)
from tests.support.tennis_scene.video_dataset import add_clip


class EmptyInput:
    version = 1

    def assemble(self, context: AssemblyContext, artifacts: Any) -> dict[str, Any]:
        return {}


@dataclass
class FailingScene:
    """Fails only after the other clip was published: the first failure stops the plan."""

    published: Path

    def process(self, inputs: dict[str, Any]) -> SceneResult:
        deadline = time.monotonic() + 60
        while not self.published.exists():
            if time.monotonic() > deadline:
                raise TimeoutError("The other clip was not published")
            time.sleep(0.01)
        raise ValueError("clip b failure")


def _register_clip(tmp_path: Path, paths: tuple[Path, ...]) -> tuple[Path, Path, tuple[Path, ...]]:
    clip_id = "match_001/clip_000"
    dataset = tmp_path / "match_001"
    clip = add_clip(dataset, clip_id)
    media = clip / "media"
    for path in paths:
        (media / path.name).write_bytes(path.read_bytes())
    paths = tuple(media / path.name for path in paths)
    return dataset, clip, paths


def test_existing_entries_and_multi_clip_plan_publish_the_same_scene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline, paths, stages = setup_pipeline(tmp_path, monkeypatch)
    dataset, clip, paths = _register_clip(tmp_path, paths)
    clip_id = "match_001/clip_000"
    root = clip / "scene"
    expected = pipeline.run(paths, video_role=PathRole.DATA, camera_ids=("cam0", "cam1", "cam2"), store_root=root, clip_id=clip_id)
    assert pipeline.last_runner is not None and pipeline.last_store is not None
    before = json.loads((root / "scene.json").read_text())
    spec = pipeline.last_runner.plan.clips[clip_id]
    source_b = replace(spec.nodes[0].context.source, clip_id="b")
    failing = FailingScene(tmp_path / "published")
    fail_node = ComponentNode("scene_assembly", failing, ComponentIO("scene_assembly", dict, SceneResult, {}, "scene_result", 2),
                              EmptyInput(), {}, AssemblyContext(source_b), {}, "test")
    failed_store = ClipStore(tmp_path / "failed", json_value(source_b))
    plan = ExecutionPlan([spec, ClipExecution("b", [fail_node], failed_store, scene_node=fail_node.name)])
    executor = PlanExecutor(plan)
    completed: list[str] = []
    def publish_completed(ready_clip: str) -> None:
        assert ready_clip == clip_id
        assert not plan.clip_complete("b")
        executor.finalize_clip(ready_clip)
        completed.append(ready_clip)
        failing.published.touch()
    with pytest.raises(ValueError, match="clip b failure"):
        executor.run(on_clip_complete=publish_completed)
    assert completed == [clip_id]
    actual, archive = executor.finalize_clip(clip_id)
    assert archive.is_file()
    finalized = (root / "scene.json").read_bytes()
    executor.finalize_clip(clip_id)
    assert (root / "scene.json").read_bytes() == finalized
    assert not list((failed_store.root / "exports").glob("*/scene.npz"))
    with pytest.raises(ValueError, match="incomplete"):
        executor.finalize_clip("b")
    for field in fields(SceneResult):
        a, b = getattr(actual, field.name), getattr(expected, field.name)
        if isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a, b)
        else:
            assert a == b
    assert plan.statuses[("b", "scene_assembly")] == "failed"
    assert {status for (clip_key, _), status in plan.statuses.items() if clip_key == clip_id} == {"cached"}
    after = json.loads((root / "scene.json").read_text())
    assert after["artifacts"] == before["artifacts"] and after["exports"] == before["exports"]

    calls: list[int] = []
    def run(videos: Sequence[Path], cameras: Sequence[str], directory: Path) -> SceneResult:
        calls.append(1)
        return pipeline.run(videos, video_role=PathRole.DATA, camera_ids=cameras,
                            store_root=directory / "scene", clip_id=clip_id)
    # publication_identity normally hashes enabled assets; all component
    # overrides are fake here, so this integration uses their fixed identity.
    first = generate_pseudo_annotations(dataset, run, pipeline_config_yaml="device: cpu\n", publication_identity={"fixture": "fixed"})
    assert first[0].status == "generated" and first[0].annotation_path is not None
    marker = json.loads(first[0].annotation_path.read_text())
    assert marker["scene_result"] == str(archive.relative_to(root)) and marker["scene_index"] == "scene.json"
    assert marker["arrays"]["ball_3d"] == {"shape": [24, 3], "dtype": "float32"}
    assert json.loads((root / "scene.json").read_text())["artifacts"] == before["artifacts"]
    assert all(stage.calls == 1 for stage in stages.values())
    second = generate_pseudo_annotations(dataset, run, pipeline_config_yaml="device: cpu\n", publication_identity={"fixture": "fixed"})
    assert second[0].status == "skipped" and calls == [1]


@pytest.mark.parametrize("clip_id", [None, "clip_000", "match_001/clip_001"])
def test_registered_media_need_their_own_clip_id_before_any_component(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clip_id: str | None
) -> None:
    pipeline, paths, stages = setup_pipeline(tmp_path, monkeypatch)
    _, clip, paths = _register_clip(tmp_path, paths)
    with pytest.raises(ValueError, match="registered clip 'match_001/clip_000': set clip_id to it"):
        pipeline.run(paths, video_role=PathRole.DATA, camera_ids=("cam0", "cam1", "cam2"),
                     store_root=clip / "scene", clip_id=clip_id)
    assert all(stage.calls == 0 for stage in stages.values())
    assert not (clip / "scene").exists()


@pytest.mark.parametrize("entry", ["single", "batch"])
def test_alternative_people_publication_requires_overwrite_of_the_match_scene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: str,
) -> None:
    fixture, paths, stages = setup_pipeline(tmp_path, monkeypatch)
    dataset, clip, _ = _register_clip(tmp_path, paths)
    record, = select_dataset_clips(dataset)
    bound = resolve_dataset_clip(dataset, record)
    root = clip / "scene"
    alternate_config = runtime(tmp_path, overrides=("people_models.detector=rfdetr-l", "people_models.pose=rtmpose-x"))
    for config in (fixture.config, alternate_config):
        materialize_assets(enabled_model_assets(config).values(), tmp_path, court=config.court_kp)
    monkeypatch.setattr("src.tennis_scene.pipeline.runtime.model_resources.require_people_checkpoint", lambda *_: None)
    monkeypatch.setattr("src.submodules.models.rfdetr.person_detector.require_rf_detr_version", lambda: None)

    def detect(component: PersonDetectionModule, request: Any, models: Any) -> Any:
        value = stages[f"person_detection/{request.video.camera_id}"].result
        if component.config.detector == "rfdetr-l":
            return replace(value, confidence=value.confidence * np.float32(.75))
        return value

    def pose(component: PersonPoseFeaturesModule, request: Any, models: Any) -> Any:
        value = stages[f"person_pose_features/{request.video.camera_id}"].result
        return replace(value, model_identity=models.identity("pose"),
                       preprocessing_identity=document_digest(component.cache_identity()))

    monkeypatch.setattr(PersonDetectionModule, "process_with_models", detect)
    monkeypatch.setattr(PersonPoseFeaturesModule, "process_with_models", pose)
    overrides = {name: stage for name, stage in stages.items()
                 if name.split("/", 1)[0] not in {"person_detection", "person_pose_features"}}

    def run_single(
        pipeline: TennisSceneOrchestrator, identity: Mapping[str, object], *, overwrite: bool = False,
    ) -> Path:
        def run(videos: Sequence[Path], cameras: Sequence[str], directory: Path) -> SceneResult:
            return pipeline.run(videos, video_role=PathRole.DATA, camera_ids=cameras,
                                store_root=directory / "scene", clip_id=record.clip_id,
                                match=MatchLayout(dataset))
        outcome, = generate_pseudo_annotations(
            dataset, run, pipeline_config_yaml="fixture: true\n", publication_identity=identity,
            continue_on_error=False, scene_export=pipeline.completed_scene_export, overwrite=overwrite,
        )
        marker = outcome.annotation_path
        assert outcome.status == "generated" and isinstance(marker, Path)
        return marker

    legacy = TennisSceneOrchestrator(fixture.config, components=overrides)
    legacy_identity = legacy.publication_identity()
    legacy_marker = run_single(legacy, legacy_identity)
    assert legacy_marker == root / "annotation.json"
    old_marker, old_index = legacy_marker.read_bytes(), (root / "scene.json").read_bytes()
    old_archive = annotation_scene_path(root, json.loads(old_marker))

    alternate = TennisSceneOrchestrator(alternate_config, components=overrides)
    alternate_identity = alternate.publication_identity()
    with pytest.raises(ValueError, match="use overwrite=true"):
        if entry == "batch":
            run_video_batch(dataset, alternate, pipeline_config_yaml="fixture: true\n", continue_on_error=False)
        else:
            run_single(alternate, alternate_identity)
    assert legacy_marker.read_bytes() == old_marker
    assert (root / "scene.json").read_bytes() == old_index
    assert annotation_scene_path(root, json.loads(old_marker)) == old_archive
    if entry == "batch":
        batch = run_video_batch(dataset, alternate, pipeline_config_yaml="fixture: true\n",
                                continue_on_error=False, synchronize_cuda=False, overwrite=True)
        assert batch.exit_code == 0
        alternate_marker = batch.outcomes[0].annotation_path
    else:
        alternate_marker = run_single(alternate, alternate_identity, overwrite=True)
        alternate.run(bound.video_paths, video_role=PathRole.DATA, camera_ids=bound.camera_ids,
                      store_root=None, clip_id=record.clip_id)
        assert legacy.last_store is not None and alternate.last_store is not None
        assert legacy.last_store.source["videos"][0]["path"] == f"clips/{record.clip_name}/media/cam0.mp4"
        assert alternate.last_store.source["videos"][0]["path"] == str(bound.video_paths[0])
        cache = alternate_config.cache_directory / alternate.last_store.source_key[:20]
        assert alternate.last_store.root == cache / "people-models/rfdetr-l+rtmpose-x"
        assert alternate.completed_scene_export().is_relative_to(alternate.last_store.root)
    assert alternate_config.output_path.parent == tmp_path / "run/people-models/rfdetr-l+rtmpose-x"
    assert alternate_marker == root / "annotation.json"
    assert completed_annotation(bound, alternate_identity) == alternate_marker
    with pytest.raises(ValueError, match="use overwrite=true"):
        completed_annotation(bound, legacy_identity)
    assert annotation_scene_path(root, json.loads(alternate_marker.read_bytes())) != old_archive


def test_recording_preserves_dataset_publication_identity_and_scene_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline, paths, stages = setup_pipeline(tmp_path, monkeypatch)
    materialize_assets(enabled_model_assets(pipeline.config).values(), tmp_path, court=pipeline.config.court_kp)
    dataset, clip, _ = _register_clip(tmp_path, paths)
    clip_id = "match_001/clip_000"
    store = clip / "scene"

    def run(videos: Sequence[Path], cameras: Sequence[str], directory: Path) -> SceneResult:
        return pipeline.run(videos, video_role=PathRole.DATA, camera_ids=cameras,
                            store_root=directory / "scene", clip_id=clip_id)

    def publish() -> tuple[str, bytes, bytes]:
        outcome, = generate_pseudo_annotations(
            dataset, run, pipeline_config_yaml="device: cpu\n",
            publication_identity=pipeline.publication_identity(), continue_on_error=False,
            scene_export=pipeline.completed_scene_export,
        )
        assert outcome.status == "generated" and outcome.annotation_path is not None
        marker = json.loads(outcome.annotation_path.read_text())
        scene = annotation_scene_path(store, marker)
        return str(marker["publication_identity_sha256"]), scene.read_bytes(), scene.with_suffix(".metadata.json").read_bytes()

    baseline = publish()
    store.rename(tmp_path / "unrecorded-scene")
    trace = tmp_path / "recording.json"
    with InferenceRecorder(trace, synchronize_cuda=False):
        recorded = publish()

    assert recorded == baseline
    assert all(stage.calls == 2 for stage in stages.values())
    data = json.loads(trace.read_text())
    assert data["status"] == "complete"
    assert any(event["stage"] == "publication" for event in data["events"])


@pytest.mark.parametrize("change", ["backend", "capture_property", "capture_options", "crop"])
def test_clip_appearance_conditions_invalidate_cached_association_and_marker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    _, paths, stages = setup_pipeline(tmp_path, monkeypatch)
    dataset, clip, paths = _register_clip(tmp_path, paths)
    bound = resolve_dataset_clip(dataset, select_dataset_clips(dataset)[0])
    cfg = runtime(tmp_path, overrides=("player_association.reuse_clip_embeddings=true",))
    materialize_assets(enabled_model_assets(cfg).values(), tmp_path, court=cfg.court_kp)
    fixture_associate = stages["player_association"].process
    association = standard_model_components(cfg, bound.camera_ids)["player_association"]
    monkeypatch.setattr(association, "process_with_models", lambda request, models: fixture_associate(request))
    pipeline = TennisSceneOrchestrator(cfg, components={**stages, "player_association": association})
    backend, orientation = "FFMPEG", 1.

    class Capture:
        def __init__(self, path: str) -> None:
            self.first_camera = Path(path) == paths[0]

        def getBackendName(self) -> str:
            return backend if self.first_camera else "FFMPEG"

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_ORIENTATION_AUTO:
                return orientation if self.first_camera else 1.
            return 0.

        def isOpened(self) -> bool:
            return True

        def release(self) -> None:
            pass

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    monkeypatch.setattr(cv2, "useOptimized", lambda: True)
    monkeypatch.delenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", raising=False)
    root = clip / "scene"
    clip_id = bound.record.clip_id
    baseline = pipeline.publication_identity()
    result = pipeline.run(paths, video_role=PathRole.DATA, camera_ids=bound.camera_ids, store_root=root, clip_id=clip_id)
    marker = publish_annotation(bound, result, pipeline_config_yaml="fixture: true\n", publication_identity=baseline)
    assert completed_annotation(bound, baseline) == marker
    assert pipeline.last_runner is not None and pipeline.last_store is not None
    previous = pipeline.last_runner
    source = previous.plan.clips[clip_id].nodes[0].context.source
    store = pipeline.last_store
    original_marker = marker.read_bytes()

    if change == "backend":
        backend = "GSTREAMER"
    elif change == "capture_property":
        orientation = 0.
    elif change == "capture_options":
        monkeypatch.setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", "video_codec;h264")
    else:
        monkeypatch.setattr(cv2, "useOptimized", lambda: False)

    publication = pipeline.publication_identity()
    assert (publication != baseline) == (change == "crop")
    with pytest.raises(ValueError, match="Stale annotation"):
        completed_annotation(bound, publication)
    with pytest.raises(ValueError, match="appearance decoder/preprocessing identity"):
        publish_annotation(bound, result, pipeline_config_yaml="fixture: true\n", publication_identity=publication)
    assert marker.read_bytes() == original_marker

    nodes = standard_definition(cfg, source, code_identity=pipeline.code_identity, overrides=pipeline.components)
    # Hold the previously saved dependencies fixed. A changed upstream ref
    # must not be what invalidates the association's own cache key.
    key = (clip_id, "player_association")
    plan = ExecutionPlan([ClipExecution(clip_id, nodes, store, targets=[key[1]])])
    plan.references.update({(clip_id, name): ref for name, ref in previous.references.items() if name != key[1]})
    assert plan.decide(key).action == "execute"
    loaded = tuple(replace(node, source="load") if node.name == key[1] else node for node in nodes)
    load_plan = ExecutionPlan([ClipExecution(clip_id, loaded, store, targets=[key[1]])])
    load_plan.references.update(plan.references)
    with pytest.raises(ValueError, match="appearance decoder/preprocessing identity"):
        load_plan.decide(key)

    new = pipeline.run(paths, video_role=PathRole.DATA, camera_ids=bound.camera_ids, store_root=root, clip_id=clip_id)
    assert pipeline.last_runner is not None
    assert pipeline.last_runner.statuses["person_appearance_features/cam0"] == "executed"
    assert pipeline.last_runner.statuses["person_appearance_features/cam1"] == ("cached" if change in {"backend", "capture_property"} else "executed")
    assert pipeline.last_runner.statuses["player_association"] == "executed"
    assert publish_annotation(bound, new, pipeline_config_yaml="fixture: true\n", publication_identity=publication) == marker
    assert completed_annotation(bound, publication) == marker


def test_decoder_change_after_planning_stops_before_reading_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    backend = "FFMPEG"
    released: list[str] = []

    class Capture:
        def isOpened(self) -> bool:
            return True

        def getBackendName(self) -> str:
            return backend

        def get(self, prop: int) -> float:
            return 0.

        def release(self) -> None:
            released.append(backend)

        def read(self) -> None:
            pytest.fail("unexpected frame read with a different decoder")

    monkeypatch.setattr(cv2, "VideoCapture", lambda _: Capture())
    path = tmp_path / "cam0.mp4"
    expected = probe_video_decoder(path)
    backend = "GSTREAMER"
    with pytest.raises(ValueError, match="Video decoder changed after planning"):
        list(OpenCVVideoFrameReader(path, expected_decoder=expected))
    assert released == ["FFMPEG", "GSTREAMER"]


def test_standalone_input_change_prevents_scene_finalization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline, paths, stages = setup_pipeline(tmp_path, monkeypatch)
    stage = stages["ball_detection/cam0"]
    process = stage.process
    def changed(inputs: Any) -> Any:
        result = process(inputs)
        paths[0].write_bytes(b"changed during inference")
        return result
    monkeypatch.setattr(stage, "process", changed)
    root = tmp_path / "store"
    with pytest.raises(ValueError, match="inputs changed during reconstruction"):
        pipeline.run(paths, video_role=PathRole.DATA, camera_ids=("cam0", "cam1", "cam2"), store_root=root)
    assert json.loads((root / "scene.json").read_text())["exports"] == {}
    assert pipeline.last_receipt["status"] == "failed"
