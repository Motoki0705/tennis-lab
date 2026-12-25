from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from src.tasks.base.model_io import bind_model_io
from src.tasks.court_detection.geometry.confidence_homography import (
    ConfidenceHomographyResult,
    ProsacOrientation,
)
from src.tasks.court_detection.geometry.hybrid_homography import (
    DEFAULT_HYBRID_CONFIG,
    HybridHomographyConfig,
    HybridHomographyResult,
)
from src.tasks.court_detection.inference.contracts import CourtPrediction
from src.tasks.court_detection.inference.predictor import (
    CourtPredictor,
)
from src.tasks.court_detection.model_io.adapters import CourtModelIOAdapter
from src.tasks.court_detection.model_io.contracts import (
    CourtKeypointPrediction,
    CourtModelSpec,
)
from src.utils.geometry.image_size import ResizeMapping
from tests.unit.tasks.court_detection.inference.test_pose_output_predictors import (
    _bundle,
    _loss_config,
    _StaticPoseModel,
)


def _predictor(
    hybrid_config: HybridHomographyConfig = DEFAULT_HYBRID_CONFIG,
) -> CourtPredictor:
    bundle = _bundle()
    model = _StaticPoseModel(bundle)
    adapter = CourtModelIOAdapter(
        CourtModelSpec(bundle, 3, 32), loss_config=_loss_config()
    )
    return CourtPredictor(
        bind_model_io(model, adapter), torch.device("cpu"), hybrid_config=hybrid_config
    )


@dataclass(frozen=True)
class KnownFit:
    """Take the place of ``HybridFit`` where a test decides the homography."""

    homography: HybridHomographyResult

    def run(self) -> HybridHomographyResult:
        return self.homography


def known_court_predictor(predict: Callable[..., CourtPrediction]) -> Any:
    """A predictor whose fits return the homography that ``predict`` already holds."""

    def hybrid_fit(prediction: CourtPrediction) -> KnownFit:
        assert prediction.homography is not None
        return KnownFit(prediction.homography)

    return SimpleNamespace(predict=predict, hybrid_fit=hybrid_fit)


def geometry_prediction(*, status: str = "ok") -> CourtPrediction:
    points = np.tile([4.0, 3.0], (14, 1))
    points[0] = [-2, 3]
    points[1] = [15, 3]
    selected: np.ndarray = np.zeros(14, dtype=bool)
    selected[[3, 4, 8, 9]] = True
    baseline = ConfidenceHomographyResult(
        np.eye(3),
        points,
        np.arange(14),
        selected,
        selected,
        np.zeros(14),
        "ok",
        ProsacOrientation.IDENTITY,
    )
    geometry = HybridHomographyResult(
        np.eye(3) if status == "ok" else None,
        points if status == "ok" else np.full((14, 2), np.nan),
        selected if status == "ok" else np.zeros(14, dtype=bool),
        np.zeros(14) if status == "ok" else np.full(14, np.nan),
        status,
        baseline,
        None,
        (),
        None,
        3,
        1,
        None,
    )
    raw = CourtKeypointPrediction(
        torch.full((14, 1, 2), 6.0),
        torch.full((14, 1), 0.8),
        torch.ones((14, 1), dtype=torch.bool),
        torch.zeros((14, 4, 6)),
    )
    return CourtPrediction(
        {"kp": raw},
        (8, 12),
        (4, 6),
        ResizeMapping((2.0, 2.0)),
        geometry,
        "synthetic_camera_view_kp14_v3_target_court:gaussian_max_v1",
    )
