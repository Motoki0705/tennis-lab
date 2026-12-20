from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.support.tennis_scene.pipeline.components.court_kp_fixtures import (
    _run_frame_zero,
)
from tests.support.tennis_scene.pipeline.components.court_kp_fixtures import (
    isolate_numerical_quality_from_component_persistence as isolate_numerical_quality_from_component_persistence,
)


def test_component_infers_only_frame_zero_and_normalizes_by_last_pixel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.unit.tasks.court_detection.inference.test_unified_predictor import (
        geometry_prediction,
    )

    prediction = geometry_prediction()
    result, calls, module = _run_frame_zero(tmp_path, monkeypatch, prediction)
    assert calls == [("read", 0), ("predict", (20, 30, 3))]
    points, _ = prediction.downstream_keypoints()
    np.testing.assert_allclose(result.keypoints[0, 0], points / [29, 19], rtol=1e-6)
    assert result.keypoints.shape == (1, 1, 14, 2) and result.frame_indices.tolist() == [0]
    assert result.diagnostics is not None
    assert result.diagnostics["observed_frame_indices"] == [0]
    assert result.diagnostics["source_frame_count"] == 1010
    assert result.diagnostics["temporal_policy"] == "static_first_frame"
    from src.tennis_scene.pipeline.runtime.model_assets import file_identity
    assert result.diagnostics["checkpoint"]["checkpoint_path"] == str(module.config.checkpoint)
    assert result.diagnostics["checkpoint"]["checkpoint_sha256"] == file_identity(module.config.checkpoint)["sha256"]
    assert result.diagnostics["cameras"][0]["frames"][0]["frame_index"] == 0
    assert result.diagnostics["cameras"][0]["frames"][0]["kp_only_prosac_orientation"] == "identity"
