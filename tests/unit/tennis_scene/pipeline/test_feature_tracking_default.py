from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from src.submodules.people_model_assets import PEOPLE_MODEL_CHECKPOINTS
from src.tasks.person_tracking.sequence import TrackingConfig
from src.tennis_scene.pipeline.components.people import person_features, pose_estimation
from src.tennis_scene.pipeline.components.people import person_tracking as module
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.recipes.assets import enabled_model_assets
from src.tennis_scene.pipeline.recipes.standard import standard_definition
from src.tennis_scene.pipeline.runtime.runner import ComponentRunner
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipStore
from src.utils.checksum import dual_sha256
from src.utils.io import json_value
from tests.unit.tennis_scene.pipeline.config_factories import (
    fake_encoder_spec,
    make_people_config,
    materialize_model_weights,
    model_component,
)
from tests.unit.tennis_scene.pipeline.test_auto_pipeline import (
    materialize_assets,
    runtime,
)
from tests.unit.tennis_scene.test_pipeline_configuration import _runtime


@pytest.mark.parametrize('body_enabled', [False, True])
def test_default_assets_and_schema_wiring_are_explicit(tmp_path: Path, body_enabled: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.tennis_scene.pipeline.contracts import ClipSource
    cfg = runtime(tmp_path, overrides=(f'gvhmr.enabled={str(body_enabled).lower()}',), legacy_people=False)
    assert cfg.tracking.method == 'strongsort_pp_pose' and not cfg.merge_duplicate_person_boxes
    assert cfg.tracking.online_config().pose_weight == .15
    assets = enabled_model_assets(cfg)
    assert assets['rfdetr-l'] == cfg.people.rfdetr_checkpoint
    assert assets['rtmpose-x'] == cfg.people.rtmpose_checkpoint
    expected = {'court', 'ball', 'rfdetr-l', 'rtmpose-x', 'tracking_encoder', 'aflink', 'association_encoder'}
    if body_enabled:
        expected.update(cfg.people.body_assets())
    assert set(assets) == expected
    assert assets['tracking_encoder'] == cfg.tracking_encoder_weights and assets['aflink'] == cfg.aflink_checkpoint
    materialize_assets(assets.values(), tmp_path, court=cfg.court_kp)
    for model in ('rfdetr-l', 'rtmpose-x'):
        pin = PEOPLE_MODEL_CHECKPOINTS[model]
        monkeypatch.setitem(PEOPLE_MODEL_CHECKPOINTS, model, replace(pin, sha256=dual_sha256(assets[model])))
    monkeypatch.setattr('src.submodules.models.rfdetr.person_detector.require_rf_detr_version', lambda: None)
    source = ClipSource('test', tuple(SourceVideo(f'cam{i}', tmp_path / f'{i}.mp4', 'hash', 5, 30., 1920, 1080) for i in range(3)))
    nodes = {n.name: n for n in standard_definition(cfg, source, code_identity='test')}
    node = nodes['person_tracking/cam0']
    assert isinstance(node.component, module.PersonTrackingModule)
    assert node.component.config == cfg.tracking
    assert node.io.version == 7 and node.io.inputs['detections'].version == 2
    assert nodes['player_selection/cam0'].io.inputs['tracks'].version == 7
    # The standard recipe declares the same runtime model across cameras and
    # across CLIP consumers; assembling it must not instantiate any model.
    for stage, alias in [('court_detection', 'court'), ('ball_detection', 'ball'),
                         ('person_detection', 'detector'), ('person_pose_features', 'pose')]:
        assert len({model_component(nodes[f'{stage}/cam{i}']).model_specs()[alias].key for i in range(3)}) == 1
    encoder_keys = {model_component(nodes[f'{stage}/cam{i}']).model_specs()['encoder'].key
                    for stage in ('person_appearance_features', 'player_selection') for i in range(3)}
    encoder_keys.add(model_component(nodes['player_association']).model_specs()['encoder'].key)
    assert len(encoder_keys) == 1
    assert model_component(nodes['pose_estimation/cam0']).model_specs() == {}
    assert set(model_component(nodes['hmr2_features']).model_specs()) == ({'features'} if body_enabled else set())
    assert set(model_component(nodes['gvhmr']).model_specs()) == ({'mesh'} if body_enabled else set())
    assert set(model_component(nodes['body_placement']).model_specs()) == ({'body'} if body_enabled else set())
    cfg.aflink_checkpoint.unlink()
    with pytest.raises(FileNotFoundError, match='AFLink'):
        standard_definition(cfg, source, code_identity='test')


@pytest.mark.parametrize('method', ['strongsort_pp', 'deep_ocsort_pose',
                                   'deep_ocsort_pose_aflink_gsi', 'invalid'])
def test_standard_pipeline_rejects_comparison_methods(method: str) -> None:
    with pytest.raises(ValueError, match='Production tracking requires'):
        _runtime([f'person_tracking.method={method}'])


@pytest.mark.parametrize(
    ("setting", "changed_nodes"),
    [("dino_detector.precision=bf16", {"person_detection"}),
     ("vitpose.precision=fp16", {"person_pose_features", "person_tracking"}),
     ("vitpose.flip_test=false", {"person_pose_features", "person_tracking"})],
)
def test_person_settings_change_only_their_stage_cache_identities(
    tmp_path: Path, setting: str, changed_nodes: set[str],
) -> None:
    overrides = ("device=cuda",)
    baseline = runtime(tmp_path, overrides=overrides)
    candidate = runtime(tmp_path, overrides=(*overrides, f"people_models.runtime.{setting}"))
    materialize_assets(enabled_model_assets(baseline).values(), tmp_path, court=baseline.court_kp)
    source = ClipSource("test", tuple(SourceVideo(f"cam{i}", tmp_path / f"{i}.mp4", "hash", 5, 30., 640, 480) for i in range(3)))
    store = ClipStore(tmp_path / "store", json_value(source))
    base, changed = [
        ComponentRunner(standard_definition(cfg, source, code_identity="test"), store).plan
        for cfg in (baseline, candidate)
    ]
    for plan, cfg in ((base, baseline), (changed, candidate)):
        for node, slot, precision in (
            ("person_detection/cam0", "detector", cfg.people.runtime.dino_detector.precision),
            ("person_pose_features/cam0", "pose", cfg.people.runtime.vitpose.precision),
        ):
            assert model_component(plan.nodes[("test", node)]).model_specs()[slot].dtype == {"fp32": "float32", "bf16": "bfloat16", "fp16": "float16"}[precision]
    # Keep the upstream references fixed to isolate the local identity changes.
    for key in base.order:
        reference = ArtifactRef(key[1], f"{key[1]}.json", "fixed-content",
                                base.nodes[key].io.output_schema, base.nodes[key].io.version, "fixed-execution")
        expected = key[1].split("/")[0] in changed_nodes
        assert (document_digest(base.decide(key).identity) != document_digest(changed.decide(key).identity)) == expected
        base.references[key] = changed.references[key] = reference


@pytest.mark.parametrize('precision', ['fp32', 'bf16', 'fp16'])
def test_pipeline_consumes_detection_features_once_and_reuses_pose(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, precision: str) -> None:
    calls: list[int] = []
    class Pose:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            assert kwargs['precision'] == precision
        def predict(self, request: Any) -> Any:
            calls.append(1)
            list(request.frames_bgr)
            values = torch.zeros((len(request.bbx_xys), 17, 3))
            values[..., 0], values[..., 1], values[..., 2] = 30., 60., 1.4
            return SimpleNamespace(keypoints=values)
        def load(self) -> None:
            pass
        def unload(self) -> None:
            pass
    class Encoder:
        name = 'clipreid_vitb16_market1501'
        input_size = (32, 16)
        def embed(self, crops: torch.Tensor) -> torch.Tensor:
            result = torch.zeros((len(crops), 1280))
            result[:, 0] = 1
            return result
    class Link:
        def __init__(self, path: Path) -> None:
            pass
        def links(self, boxes: np.ndarray, observed: np.ndarray) -> tuple[dict[int, int], list[Any]]:
            return {i: i for i in range(len(boxes))}, []
    monkeypatch.setattr(person_features, 'ViTPosePose2D', Pose)
    monkeypatch.setattr(module, 'AFLink', Link)
    monkeypatch.setattr(person_features, 'OpenCVVideoFrameReader', lambda *a, **k:
        [SimpleNamespace(index=i, frame=np.zeros((180, 180, 3), np.uint8)) for i in range(5)])
    video = SourceVideo('cam0', tmp_path / 'unused.mp4', 'hash', 5, 30., 180, 180)
    detections = PersonDetectionOutput('cam0', np.arange(6, dtype=np.int64),
        np.tile(np.array([[10, 20, 50, 120]], np.float32), (5, 1)), np.full(5, .9, np.float32),
        np.array([0, 2, 4, 6, 8], np.int64))
    people = make_people_config(tmp_path)
    people = replace(people, runtime=replace(people.runtime, device='cuda' if precision == 'fp16' else 'cpu',
        vitpose=replace(people.runtime.vitpose, precision=precision)))
    feature_node = person_features.PersonPoseFeaturesModule(people)
    assert feature_node.model_specs()['pose'].dtype == {'fp32': 'float32', 'bf16': 'bfloat16', 'fp16': 'float16'}[precision]
    poses = materialize_model_weights(person_features.PersonPoseFeaturesModule(people)).process(person_features.PersonFeaturesInput(video, detections))
    appearance = materialize_model_weights(person_features.PersonAppearanceFeaturesModule(fake_encoder_spec(Encoder))).process(
        person_features.PersonAppearanceFeaturesInput(video, detections))
    tracker = module.PersonTrackingModule(TrackingConfig(), aflink_checkpoint=tmp_path / 'af.pth',
        expected_pose=feature_node.model_specs()['pose'], expected_encoder=fake_encoder_spec(Encoder))
    result = tracker.process(module.PersonTrackingInput(video, detections, poses, appearance))
    assert len(calls) == 1 and result.evidence is not None
    assert result.evidence.encoder_identity == document_digest(fake_encoder_spec(Encoder).key)
    assert result.evidence.detection_rows.tolist() == [[-1, -1, 4, 6, 8]]
    def forbidden(*a: Any, **k: Any) -> Any:
        raise AssertionError('Pose must not be recomputed')
    monkeypatch.setattr(pose_estimation, 'ViTPosePose2D', forbidden)
    pose = pose_estimation.PoseEstimationModule(people, require_evidence=True)
    observed = pose.process(pose_estimation.PoseEstimationInput(video, result))
    assert observed.confidence[0, 2, 0, 0] == np.float32(1.4)
    with pytest.raises(ValueError, match='lost per-detection'):
        pose.process(pose_estimation.PoseEstimationInput(video, replace(result, evidence=None)))


@pytest.mark.parametrize('name,version', [('person_tracking/cam0', 5), ('person_tracking/cam0', 6), ('person_appearance_features/cam0', 1), ('person_appearance_features/cam0', 2), ('person_pose_features/cam0', 1), ('player_selection/cam0', 2), ('pose_estimation/cam0', 1)])
def test_pre_split_schema_cannot_bind_to_new_pipeline(tmp_path: Path, name: str, version: int) -> None:
    from src.tennis_scene.pipeline.contracts import ClipSource
    from src.tennis_scene.pipeline.runtime.execution_plan import (
        ClipExecution,
        ExecutionPlan,
    )
    from src.tennis_scene.pipeline.storage.clip_store import ClipStore
    cfg = runtime(tmp_path, overrides=('gvhmr.enabled=false',))
    materialize_assets(enabled_model_assets(cfg).values(), tmp_path, court=cfg.court_kp)
    source = ClipSource('test', tuple(SourceVideo(f'cam{i}', tmp_path / f'{i}.mp4', 'hash', 5, 30., 1920, 1080) for i in range(3)))
    nodes = standard_definition(cfg, source, code_identity='test')
    incompatible = tuple(replace(node, io=replace(node.io, version=version)) if node.name == name else node for node in nodes)
    with pytest.raises(ValueError, match='Incompatible artifact binding'):
        ExecutionPlan([ClipExecution(source.clip_id, incompatible, ClipStore(tmp_path / 'store', {}))])
