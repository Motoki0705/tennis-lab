"""GVHMR consumes persisted HMR2 features and selected segment observations."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.tennis_scene.pipeline.components.body.body_view_selection import (
    BodyViewSelectionOutput,
)
from src.tennis_scene.pipeline.components.body.gvhmr import GVHMRModule
from src.tennis_scene.pipeline.components.body.hmr2_features import (
    HMR2FeaturesOutput,
)
from tests.support.tennis_scene.pipeline.components.gvhmr_fixtures import selected
from tests.unit.tennis_scene.pipeline.config_factories import (
    make_people_config,
)


def test_invalid_body_input_fails_before_image_feature_extraction(tmp_path: Path) -> None:
    request = selected(tmp_path).selection.selections[0].requests[0]
    with pytest.raises(ValueError, match='ordered source frames'):
        replace(request, source_frames=np.array([0, 2, 2], np.int64))
    with pytest.raises(ValueError, match='shape mismatch'):
        replace(request, keypoints=np.zeros((3, 16, 3), np.float32))


@pytest.mark.parametrize('wrong', ['clip', 'person', 'camera', 'video', 'segment_count', 'frames', 'missing_person'])
def test_features_from_another_source_fail_before_mesh_load(tmp_path: Path, wrong: str) -> None:
    inputs = selected(tmp_path)
    body = inputs.features.bodies[0]
    if wrong == 'clip':
        features = replace(inputs.features, clip_id='another')
    elif wrong == 'missing_person':
        features = replace(inputs.features, bodies=())
    else:
        if wrong == 'person':
            body = replace(body, person_id=3)
        elif wrong == 'camera':
            body = replace(body, camera_id='cam0')
        elif wrong == 'video':
            body = replace(body, video_sha256='wrong')
        elif wrong == 'segment_count':
            body = replace(body, segments=())
        else:
            body = replace(body, segments=(replace(body.segments[0], source_frames=np.array([1, 2, 4], np.int64)),))
        features = replace(inputs.features, bodies=(body,))
    with pytest.raises(ValueError, match='HMR2 features do not match'):
        GVHMRModule(make_people_config(tmp_path)).process(replace(inputs, features=features))


def test_empty_body_selection_needs_no_weights(tmp_path: Path) -> None:
    inputs = selected(tmp_path)
    empty = replace(inputs, selection=BodyViewSelectionOutput(()), features=HMR2FeaturesOutput('clip', ()))
    result = GVHMRModule(make_people_config(tmp_path)).process(empty)
    assert not result.bodies
