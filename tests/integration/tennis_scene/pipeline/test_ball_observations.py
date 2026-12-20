from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.pipeline.components.ball.ball_detection import (
    BallDetectionOutput,
)
from tests.support.tennis_scene.pipeline.auto_pipeline import setup_pipeline


def test_current_ball_points_uses_gated_detector_observations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.tennis_scene.pipeline.components.ball.selection.contracts import (
        SelectionReason,
    )
    from src.tennis_scene.pipeline.orchestration.source import build_clip_source
    from src.tennis_scene.pipeline.recipes.standard import standard_definition
    from src.tennis_scene.pipeline.runtime.runner import ComponentRunner
    from src.tennis_scene.pipeline.storage.clip_store import ClipStore
    from src.utils.io import json_value
    from tests.support.tennis_scene.ball_selection import synthetic_evidence

    pipeline, paths, stages = setup_pipeline(tmp_path, monkeypatch)
    source = build_clip_source(paths, ("cam0", "cam1", "cam2"))
    frames: NDArray[np.int64] = np.arange(source.num_frames, dtype=np.int64)
    maps: NDArray[np.float32] = np.zeros((len(frames), 36, 64), np.float32)
    maps[frames, 6, 5 + frames] = .91
    maps[8, 30, 55], maps[8, 6, 13] = .99, .72
    maps[10] = 0
    evidence = synthetic_evidence(maps, source.size)
    observed = ~np.isin(frames, [8, 10])
    uv = np.column_stack(((5 + frames) * 1279 / 63, np.full(len(frames), 6 * 719 / 35))).astype(np.float32)
    detections = BallDetectionOutput(
        "cam0", frames, np.where(observed[:, None], uv, 0), np.where(observed, .91, 0).astype(np.float32),
        observed, observed.astype(np.uint8), "model_score", evidence,
    )
    stages["ball_detection/cam0"].result = detections
    store = ClipStore(tmp_path / "selector-store", json_value(source))
    current = ComponentRunner(standard_definition(pipeline.config, source, code_identity="test", overrides=stages), store)
    node = "ball_points/cam0"
    current.run([node])
    points = current.output(node)
    assert points.selection.method == "current"
    assert points.selection.reason[8] == SelectionReason.LINEAR_GATE
    assert points.selection.candidates.eligible[8, 0]
    assert points.selection.selected_index[[7, 8, 10]].tolist() == [0, -1, -1]
    assert points.observed[[7, 8, 10]].tolist() == [True, False, False]
    np.testing.assert_array_equal(points.confidence[[7, 8, 10]], np.array([.91, 0, 0], np.float32))
    np.testing.assert_array_equal(points.selection.before_loess_uv_px[7], uv[7])
    assert points.selection.timestamps_s is None
    assert points.selection.track_start is None
