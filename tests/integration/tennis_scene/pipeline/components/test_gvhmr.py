from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from src.tennis_scene.pipeline.components.body.body_view_selection import (
    BodyViewSelectionOutput,
)
from src.tennis_scene.pipeline.components.body.gvhmr import GVHMRInput, GVHMRModule
from tests.support.tennis_scene.pipeline.components.gvhmr_fixtures import selected
from tests.unit.tennis_scene.pipeline.config_factories import (
    make_people_config,
    materialize_model_weights,
)


def test_only_mesh_model_runs_on_declared_saved_features(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    class Mesh:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass
        def predict(self, request: Any) -> Any:
            calls.append('mesh')
            assert request.kp2d.shape == (3, 17, 3)
            assert request.K_fullimg.shape == (3, 3)
            assert request.f_imgseq.dtype == torch.float32
            torch.testing.assert_close(request.f_imgseq[:, 0], torch.tensor([3., 8., 17.]))
            return SimpleNamespace(smpl_params_incam={name: request.f_imgseq[:, :1].repeat(1, width) for name, width in
                [('body_pose', 63), ('global_orient', 3), ('betas', 10), ('transl', 3)]})
        def load(self) -> None:
            pass
        def unload(self) -> None:
            calls.append('mesh_unload')
    monkeypatch.setattr('src.tennis_scene.pipeline.components.body.gvhmr.GvhmrMeshRecovery', Mesh)
    module = materialize_model_weights(GVHMRModule(make_people_config(tmp_path)))
    assert set(module.model_specs()) == {'mesh'}
    result = module.process(selected(tmp_path))
    assert result.bodies[0].person_id == 7 and result.bodies[0].camera_id == 'cam1'
    np.testing.assert_array_equal(result.bodies[0].segments[0].source_frames, [0, 2, 4])
    np.testing.assert_array_equal(result.bodies[0].segments[0].parameters.transl[:, 0], [3, 8, 17])
    assert result.bodies[0].segments[0].observed_samples == 3
    assert calls == ['mesh', 'mesh_unload']


def test_gvhmr_batches_equal_lengths_and_preserves_person_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = selected(tmp_path)
    choice = first.selection.selections[0]
    body = first.features.bodies[0]
    segment = body.segments[0]
    last = replace(choice.requests[0], source_frames=np.array([3, 7], np.int64),
                   keypoints=choice.requests[0].keypoints[:2], boxes_xys=choice.requests[0].boxes_xys[:2])
    choices = (choice, replace(choice, person_id=2), replace(choice, person_id=9, requests=(last,), observed_samples=(2,)))
    bodies = (
        body,
        replace(body, person_id=2, segments=(replace(segment, features=segment.features + 100),)),
        replace(body, person_id=9, segments=(replace(segment, source_frames=last.source_frames, features=segment.features[:2] + 200),)),
    )
    calls: list[list[tuple[int, float]]] = []

    class Mesh:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def load(self) -> None:
            pass

        def unload(self) -> None:
            pass

        def predict_batch(self, requests: list[Any]) -> list[Any]:
            calls.append([(len(row.kp2d), float(row.f_imgseq[0, 0])) for row in requests])
            return [
                SimpleNamespace(smpl_params_incam={
                    name: row.f_imgseq[:, :1].repeat(1, width)
                    for name, width in (("body_pose", 63), ("global_orient", 3), ("betas", 10), ("transl", 3))
                })
                for row in requests
            ]

        def predict(self, request: Any) -> Any:
            return self.predict_batch([request])[0]

    monkeypatch.setattr("src.tennis_scene.pipeline.components.body.gvhmr.GvhmrMeshRecovery", Mesh)
    config = make_people_config(tmp_path)
    runtime = replace(config.runtime, gvhmr=replace(config.runtime.gvhmr, batch_size=2))
    module = materialize_model_weights(GVHMRModule(replace(config, runtime=runtime)))
    result = module.process(GVHMRInput(first.source, BodyViewSelectionOutput(choices), replace(first.features, bodies=bodies)))
    assert calls == [[(3, 3), (3, 103)], [(2, 203)]]
    assert [value.person_id for value in result.bodies] == [7, 2, 9]
    for value, expected in zip(result.bodies, [[3, 8, 17], [103, 108, 117], [203, 208]], strict=True):
        np.testing.assert_array_equal(value.segments[0].parameters.transl[:, 0], expected)
