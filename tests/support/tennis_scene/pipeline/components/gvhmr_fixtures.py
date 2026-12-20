from __future__ import annotations

from pathlib import Path

import numpy as np

from src.tennis_scene.pipeline.components.body.body_view_selection import (
    BodySelection,
    BodyViewSelectionOutput,
)
from src.tennis_scene.pipeline.components.body.gvhmr import GVHMRInput
from src.tennis_scene.pipeline.components.body.hmr2_features import (
    HMR2BodyFeatures,
    HMR2FeatureSegment,
    HMR2FeaturesOutput,
)
from src.tennis_scene.pipeline.components.body.types import BodyRecoveryRequest
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo


def selected(tmp_path: Path) -> GVHMRInput:
    source = ClipSource('clip', (SourceVideo('cam1', tmp_path / 'cam1.mp4', 'video-sha', 8, 30., 640, 480),))
    request = BodyRecoveryRequest(tmp_path / 'cam1.mp4', np.array([0, 2, 4], np.int64),
        np.zeros((3, 17, 3), np.float32), np.ones((3, 3), np.float32) * 100,
        (640, 480), np.eye(3, dtype=np.float64))
    features = np.tile(np.array([3, 8, 17], np.float32)[:, None], (1, 1024))
    return GVHMRInput(source, BodyViewSelectionOutput((BodySelection(7, 'cam1', (request,), (3,)),)),
        HMR2FeaturesOutput('clip', (HMR2BodyFeatures(7, 'cam1', 'video-sha', (HMR2FeatureSegment(0, request.source_frames, features),)),)))
