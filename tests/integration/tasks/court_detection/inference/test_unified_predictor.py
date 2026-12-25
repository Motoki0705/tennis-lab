from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image

from src.tasks.base.model_io import bind_model_io
from src.tasks.court_detection.data.contracts import (
    CourtTargetBundleSpec,
    CourtTargetSpec,
)
from src.tasks.court_detection.geometry.hybrid_homography import (
    DEFAULT_HYBRID_CONFIG,
    HybridHomographyResult,
)
from src.tasks.court_detection.inference.contracts import CourtPrediction
from src.tasks.court_detection.inference.predictor import (
    CourtKeypointPredictor,
    CourtPredictor,
)
from src.tasks.court_detection.model_io.adapters import CourtModelIOAdapter
from src.tasks.court_detection.model_io.contracts import (
    CourtKeypointPrediction,
    CourtModelSpec,
)
from src.tasks.court_detection.models.dinov3_dpt import CourtModelOutput
from src.utils.schema.court import GROUND_COURT_KP_NAMES
from tests.support.tasks.court_detection.inference.unified_predictor_fixtures import (
    _predictor,
    geometry_prediction,
)
from tests.unit.tasks.court_detection.inference.test_pose_output_predictors import (
    _bundle,
    _loss_config,
    _StaticPoseModel,
)


@pytest.mark.parametrize("cap", [9, 14, 100])
def test_downstream_kp_cap_is_enforced_before_loading_or_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cap: int
) -> None:
    import src.tasks.court_detection.inference.predictor as module

    config = replace(DEFAULT_HYBRID_CONFIG, max_kp=cap)
    load = Mock(side_effect=AssertionError("Invalid settings must fail before loading"))
    monkeypatch.setattr(module, "load_court_checkpoint", load)
    with pytest.raises(ValueError, match="cap between 4 and 8"):
        CourtPredictor.load_from_checkpoint(
            tmp_path / "model.ckpt", device="cpu", hybrid_config=config
        )
    load.assert_not_called()
    with pytest.raises(ValueError, match="cap between 4 and 8"):
        _predictor(config)


def test_raw_multihead_request_runs_one_forward_and_preserves_all_heads() -> None:
    predictor = _predictor()
    forward = Mock(wraps=predictor.model.forward)
    predictor.model.forward = forward
    result = predictor.predict(torch.zeros(1, 3, 5, 6), postprocess="none")
    assert forward.call_count == 1
    assert set(result.raw_heads) == {"kp", "seg", "line"}
    assert result.homography is None
    assert result.original_size_hw == result.native_size_hw == (5, 6)
    raw = result.raw_heads["kp"]
    assert isinstance(raw, CourtKeypointPrediction)
    assert raw.heatmaps.shape == (1, 5, 6)
    with pytest.raises(ValueError, match="requires explicit"):
        result.downstream_keypoints()


def test_prepared_batch_keeps_per_image_pixel_geometry() -> None:
    predictor = _predictor()
    image_a: np.ndarray = np.full((20, 30, 3), 9, np.uint8)
    image_b: np.ndarray = np.full((40, 60, 3), 17, np.uint8)

    def forward(images: torch.Tensor) -> CourtModelOutput:
        output: CourtModelOutput = _StaticPoseModel(predictor.adapter.spec.target_bundle)(images)
        logits = output.dense_logits["kp"]
        logits.fill_(-12)
        for row in range(len(images)):
            x = 5 if images[row, 0, 0, 0] < -1.9 else 9
            logits[row, 0, 7, x] = 12
        return output

    called = Mock(side_effect=forward)
    predictor.model.forward = called
    prepared = [predictor.prepare_batch_image(image) for image in (image_a, image_b)]
    predictions = predictor.predict_prepared(prepared, postprocess="none", heads=("kp",))
    assert called.call_count == 1 and len(called.call_args.args[0]) == 2
    for prediction, image, model_x in zip(predictions, (image_a, image_b), (5, 9), strict=True):
        assert isinstance(prediction, CourtPrediction)
        raw = prediction.raw_heads["kp"]
        assert isinstance(raw, CourtKeypointPrediction)
        height, width = prediction.native_size_hw
        original_h, original_w = image.shape[:2]
        torch.testing.assert_close(raw.keypoints[0, 0], torch.tensor([
            (model_x + 0.5) * original_w / width - 0.5, 7.5 * original_h / height - 0.5,
        ]))


@pytest.mark.parametrize("pose_long_side", [False, True])
def test_hybrid_receives_one_forward_original_pixel_kp_and_native_line(
    monkeypatch: pytest.MonkeyPatch,
    pose_long_side: bool,
) -> None:
    import src.tasks.court_detection.inference.predictor as module

    targets = dict(_bundle().targets)
    targets["kp"] = CourtTargetSpec(
        "kp",
        "test_ordered_kp14",
        14,
        GROUND_COURT_KP_NAMES,
        torch.float32,
        False,
    )
    bundle = CourtTargetBundleSpec(targets)

    class OrderedModel(_StaticPoseModel):
        calls = 0

        def forward(
            self, x: torch.Tensor, *args: Any, **kwargs: Any
        ) -> CourtModelOutput:
            image = x
            self.calls += 1
            output = super().forward(image, *args, **kwargs)
            logits = dict(output.dense_logits)
            logits["kp"] = image.new_full((1, 14, *image.shape[-2:]), -8)
            logits["kp"][:, :, 10, 10] = 8
            if pose_long_side:
                logits["kp"][:, :, -1, -1] = (
                    12  # Padding must not consume the only peak.
                )
            return CourtModelOutput(logits, output.pose)

    model = OrderedModel(bundle)
    adapter = CourtModelIOAdapter(
        CourtModelSpec(bundle, 3, 32, pose_long_side=pose_long_side),
        loss_config=_loss_config(),
    )
    predictor = CourtPredictor(
        bind_model_io(model, adapter), torch.device("cpu"), subpixel_refine=False
    )
    captured: dict[str, Any] = {}

    def fit(
        template: np.ndarray,
        points: np.ndarray,
        scores: np.ndarray,
        line: np.ndarray,
        **kwargs: Any,
    ) -> HybridHomographyResult:
        captured.update(
            template=template, points=points, scores=scores, line=line, **kwargs
        )
        result: HybridHomographyResult | None = geometry_prediction().homography
        assert result is not None
        return result

    monkeypatch.setattr(module, "estimate_hybrid_homography", fit)
    image = Image.new("RGB", (31, 17))
    deferred = predictor.predict(image, postprocess="none", heads=("kp", "line"))
    assert deferred.homography is None and not captured
    assert predictor.hybrid_fit(deferred).run() is not None
    later = dict(captured)
    model.calls = 0
    result = predictor.predict(image)
    assert model.calls == 1
    assert later.keys() == captured.keys()
    for name, value in captured.items():
        np.testing.assert_equal(later[name], value)
    assert captured["image_size_hw"] == (17, 31)
    native_h, native_w = captured["line"].shape
    np.testing.assert_allclose(
        captured["points"],
        np.tile(
            [10 * 31 / 32, 10 * 31 / 32]
            if pose_long_side
            else [10.5 * 31 / native_w - 0.5, 10.5 * 17 / native_h - 0.5],
            (14, 1),
        ),
        atol=1e-5,
    )
    # LINE returns to the image through the same mapping as the KP above.
    line_mapping = captured["image_from_line"]
    np.testing.assert_allclose(
        np.multiply(10, line_mapping.scale_xy) + line_mapping.offset_xy, captured["points"][0], atol=1e-5,
    )
    assert result.source_from_model == line_mapping
    if pose_long_side:
        assert result.native_size_hw == (18, 32)
        assert captured["line"].shape == (18, 32)
    raw = CourtKeypointPredictor(
        bind_model_io(model, adapter), torch.device("cpu"), subpixel_refine=False
    ).predict(Image.new("RGB", (31, 17)))
    expected = result.raw_heads["kp"]
    assert isinstance(expected, CourtKeypointPrediction)
    torch.testing.assert_close(raw.keypoints, expected.keypoints)
    assert bool(raw.valid.all())
    assert captured["edges"].shape == (9, 2)
    assert captured["config"].max_kp == 8
    assert (
        np.max(np.abs(captured["template"])) < 12
    )  # metres, not the paper's raster pixels
    assert np.all(captured["line"] == 0.5)
    raw = result.raw_heads["kp"]
    assert isinstance(raw, CourtKeypointPrediction)
    np.testing.assert_array_equal(captured["points"], raw.keypoints[:, 0])


def test_fitted_visibility_is_not_the_selected_observation_mask() -> None:
    prediction = geometry_prediction()
    points, valid = prediction.downstream_keypoints()
    assert prediction.homography is not None
    assert prediction.homography.selected.sum() == 4
    assert valid.sum() == 12
    assert not valid[:2].any()
    np.testing.assert_array_equal(points[:2], [[-2, 3], [15, 3]])
    raw = prediction.raw_heads["kp"]
    assert isinstance(raw, CourtKeypointPrediction)
    assert torch.all(raw.keypoints == 6)
