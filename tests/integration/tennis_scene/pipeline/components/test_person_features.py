from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from src.tennis_scene.pipeline.components.people import person_features as module
from tests.support.tennis_scene.pipeline.components.person_features_fixtures import (
    Encoder,
    inputs,
    reader,
)
from tests.unit.tennis_scene.pipeline.config_factories import (
    fake_encoder_spec,
    make_people_config,
    materialize_model_weights,
)


def test_separate_passes_publish_reload_and_cache_without_model_overlap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import contextmanager

    from src.tennis_scene.pipeline.components.people.person_detection import (
        PersonDetectionModule,
    )
    from src.tennis_scene.pipeline.contracts import AssemblyContext, ClipSource
    from src.tennis_scene.pipeline.input_assembly.preprocessing import (
        PersonAppearanceFeaturesInputAssembler,
        PersonDetectionInputAssembler,
        PersonPoseFeaturesInputAssembler,
    )
    from src.tennis_scene.pipeline.runtime.execution_plan import (
        ClipExecution,
        ComponentNode,
        ExecutionPlan,
    )
    from src.tennis_scene.pipeline.runtime.inference_runtime import model_identities
    from src.tennis_scene.pipeline.runtime.model_assets import file_identity
    from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
    from src.tennis_scene.pipeline.storage.clip_store import ClipStore
    from tests.unit.tennis_scene.pipeline.test_auto_pipeline import FixedStage

    original = inputs(tmp_path)
    people = make_people_config(tmp_path)
    class Pose:
        def __init__(self, *a: Any, **kw: Any) -> None: pass
        def load(self) -> None: pass
        def unload(self) -> None: pass
        def predict(self, request: Any) -> Any:
            list(request.frames_bgr)
            values = torch.zeros((len(request.bbx_xys), 17, 3))
            values[..., :2] = request.bbx_xys[:, None, :2]
            return SimpleNamespace(keypoints=values)
    monkeypatch.setattr(module, 'ViTPosePose2D', Pose)
    monkeypatch.setattr(module, 'OpenCVVideoFrameReader', reader)
    source = ClipSource('clip', (replace(original.video, camera_id='cam0'), replace(original.video, camera_id='cam1')))
    nodes = []
    for video in source.videos:
        camera = video.camera_id
        context = AssemblyContext(source, camera)
        detection = replace(original.detections, camera_id=camera)
        fixed = FixedStage(detection)
        fixed.io = PersonDetectionModule.io
        nodes.append(ComponentNode(f'person_detection/{camera}', fixed, fixed.io, PersonDetectionInputAssembler(), {}, context, {}, 'test'))
        pose = materialize_model_weights(module.PersonPoseFeaturesModule(people))
        appearance = materialize_model_weights(module.PersonAppearanceFeaturesModule(fake_encoder_spec(Encoder), batch_size=3))
        nodes.append(ComponentNode(f'person_pose_features/{camera}', pose, pose.io, PersonPoseFeaturesInputAssembler(),
            {'detections': f'person_detection/{camera}'}, context, {'models': model_identities(pose.model_specs(), file_identity)}, 'test',
            after_components=('person_detection',)))
        nodes.append(ComponentNode(f'person_appearance_features/{camera}', appearance, appearance.io, PersonAppearanceFeaturesInputAssembler(),
            {'detections': f'person_detection/{camera}'}, context, {'models': model_identities(appearance.model_specs(), file_identity)}, 'test',
            after_components=('person_detection', 'person_pose_features')))
    active: set[str] = set()
    events: list[tuple[str, str]] = []
    @contextmanager
    def model_event(action: str, model: str, **attributes: Any) -> Any:
        events.append((action, model))
        if action == 'load':
            assert not active, 'ViTPose and CLIP must occupy separate passes'
            active.add(model)
        yield
        if action == 'unload':
            active.remove(model)
    store = ClipStore(tmp_path / 'store', {'clip_id': source.clip_id}, memory_entries=0)
    clip = ClipExecution(source.clip_id, tuple(nodes), store)
    plan = ExecutionPlan([clip])
    executor = PlanExecutor(plan, model_event=model_event)
    executor.run()
    assert events == [('load', 'vitpose'), ('unload', 'vitpose'), ('load', 'appearance'), ('unload', 'appearance')]
    assert not active
    result = executor.output(('clip', 'person_appearance_features/cam1'))
    np.testing.assert_array_equal(result.source_rows, [3, 8, 11, 19])
    events.clear()
    cached = ExecutionPlan([clip])
    PlanExecutor(cached, model_event=model_event).run()
    assert set(cached.statuses.values()) == {'cached'} and not events
    loaded = ExecutionPlan([replace(clip, nodes=tuple(replace(n, source='load') for n in nodes))])
    PlanExecutor(loaded, model_event=model_event).run()
    assert set(loaded.statuses.values()) == {'loaded'} and not events
