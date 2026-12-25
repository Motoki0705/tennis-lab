"""Single forward, explicit geometry, raw-head compatibility and masked output."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from src.tasks.court_detection.geometry.confidence_homography import (
    ProsacOrientation,
)
from src.tasks.court_detection.model_io.contracts import (
    CourtModelIOError,
)
from tests.support.tasks.court_detection.inference.unified_predictor_fixtures import (
    _predictor,
    geometry_prediction,
)


@pytest.mark.parametrize(
    "options",
    [
        {"heads": ("semantic_line",), "postprocess": "none"},
        {"heads": ("line",)},
        {"postprocess": "invalid"},
    ],
)
def test_invalid_head_or_geometry_requests_fail_before_forward(
    options: dict[str, Any],
) -> None:
    predictor = _predictor()
    forward = Mock(wraps=predictor.model.forward)
    predictor.model.forward = forward
    with pytest.raises(CourtModelIOError):
        predictor.predict(torch.zeros(1, 3, 5, 6), **options)
    forward.assert_not_called()


def test_noncanonical_kp_cannot_silently_enter_hybrid() -> None:
    predictor, image = _predictor(), torch.zeros(1, 3, 5, 6)
    with pytest.raises(CourtModelIOError, match="ordered KP14"):
        predictor.predict(image)
    raw = predictor.predict(image, postprocess="none", heads=("kp", "line"))
    with pytest.raises(CourtModelIOError, match="ordered KP14"):
        predictor.hybrid_fit(raw)


def test_failed_geometry_is_zero_masked_and_json_safe_without_fallback() -> None:
    prediction = geometry_prediction(status="insufficient_line_support")
    points, valid = prediction.downstream_keypoints()
    assert np.isfinite(points).all() and not points.any() and not valid.any()
    diagnostic = prediction.geometry_diagnostics()
    assert diagnostic["status"] == "insufficient_line_support"
    assert diagnostic["homography_court_metres_to_image_pixels"] is None
    assert diagnostic["selected_keypoints"] == []
    json.dumps(diagnostic, allow_nan=False)
    with pytest.raises(ValueError, match="requires explicit"):
        replace(prediction, homography=None).downstream_keypoints()


@pytest.mark.parametrize("hybrid_status", ["ok", "insufficient_line_support"])
@pytest.mark.parametrize("orientation", [*ProsacOrientation, None])
def test_geometry_diagnostics_records_the_kp_only_orientation_independently(
    hybrid_status: str,
    orientation: ProsacOrientation | None,
) -> None:
    prediction = geometry_prediction(status=hybrid_status)
    assert prediction.homography is not None
    baseline = replace(
        prediction.homography.kp_only,
        status="ok" if orientation is not None else "prosac_failed",
        prosac_orientation=orientation,
    )
    prediction = replace(
        prediction, homography=replace(prediction.homography, kp_only=baseline)
    )
    diagnostic = json.loads(
        json.dumps(prediction.geometry_diagnostics(), allow_nan=False)
    )
    assert diagnostic["status"] == hybrid_status
    assert diagnostic["kp_only_status"] == baseline.status
    assert diagnostic["kp_only_prosac_orientation"] == (
        None if orientation is None else orientation.value
    )
    assert replace(prediction, homography=None).geometry_diagnostics() == {
        "status": "not_requested"
    }
