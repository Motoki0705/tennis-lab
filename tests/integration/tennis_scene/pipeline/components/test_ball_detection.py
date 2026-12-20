from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

import src.tennis_scene.pipeline.components.ball.ball_detection as ball_component
from src.tasks.ball_detection.model_io import BallPrediction
from src.tasks.ball_detection.model_io.contracts import BallCandidateConfig
from src.tennis_scene.pipeline.components.ball.ball_detection import (
    BallDetectionModule,
)
from src.tennis_scene.pipeline.contracts import SourceVideo
from src.utils.video import FramePacket
from tests.support.tennis_scene.pipeline.components.ball_detection_fixtures import (
    _prediction,
    _TypedBallPredictor,
)
from tests.unit.tennis_scene.pipeline.config_factories import (
    make_ball_config,
    make_x3d_ball_config,
)


def test_predict_video_consumes_typed_task_prediction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    packets: list[FramePacket] = [
        FramePacket(
            index=index,
            frame=np.zeros((4, 6, 3), dtype=np.uint8),
            original_size=(6, 4),
        )
        for index in range(2)
    ]
    monkeypatch.setattr(
        ball_component,
        "OpenCVVideoFrameReader",
        lambda _path, *, max_frames: packets[:max_frames],
    )
    config = replace(make_ball_config(tmp_path), image_size=(4, 6))
    module = BallDetectionModule(config)
    predictor = _TypedBallPredictor()

    coords, confidence, evidence = module._predict_video(SourceVideo("cam", tmp_path / "unused.mp4", "hash", 2, 30., 6, 4), predictor)

    np.testing.assert_allclose(coords, [[0.1, 0.2], [0.3, 0.4]])
    np.testing.assert_allclose(confidence, [0.6, 0.8])
    np.testing.assert_allclose(evidence.candidate_scores[:, :2], [[.6, .04], [.8, .04]])


@pytest.mark.parametrize("expected_normalization", [False, True])
def test_video_to_predictor_is_always_raw_rgb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, expected_normalization: bool,
) -> None:
    frame = np.tile(np.array([64, 128, 255], dtype=np.uint8), (4, 6, 1))
    packets = [FramePacket(index=i, frame=frame, original_size=(6, 4)) for i in range(2)]
    monkeypatch.setattr(ball_component, "OpenCVVideoFrameReader", lambda *args, **kwargs: packets)

    class CapturingPredictor(_TypedBallPredictor):
        def predict(self, images: torch.Tensor, *, candidate_config: BallCandidateConfig) -> BallPrediction:
            expected = torch.tensor([255, 128, 64], dtype=torch.float32) / 255
            torch.testing.assert_close(images[0, 0, :, 0, 0], expected)
            return super().predict(images, candidate_config=candidate_config)

    module = BallDetectionModule(replace(make_ball_config(tmp_path), image_size=(4, 6),
                                         normalize_imagenet=expected_normalization))
    predictor = CapturingPredictor()
    module._predict_video(SourceVideo("cam", tmp_path / "unused.mp4", "hash", 2, 30., 6, 4), predictor)


@pytest.mark.parametrize("batch_size", [1, 3])
def test_x3d_windows_keep_native_rgb_and_reset_mdd_per_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, batch_size: int) -> None:
    from src.tasks.ball_detection.preprocessing.rgb_mdd import RGBToRGBMDD
    from src.utils.video.transforms import BgrToRgbUint8Transform

    # Spatial resize is tested separately; keep this owner/MDD test tiny.
    monkeypatch.setattr(ball_component, "BgrToRgbUint8Transform", lambda **_: BgrToRgbUint8Transform(image_size=(4, 6)))
    packets = [FramePacket(index=i, frame=np.full((4, 6, 3), i, np.uint8), original_size=(6, 4)) for i in range(69)]
    monkeypatch.setattr(ball_component, "OpenCVVideoFrameReader", lambda *a, **kw: packets)
    seen = []

    class Predictor:
        configured_frames = 32

        def predict(self, images: torch.Tensor, *, candidate_config: BallCandidateConfig) -> BallPrediction:
            assert images.dtype == torch.uint8
            features = RGBToRGBMDD(frames=self.configured_frames)(images)
            assert features[:, 3:, 0].count_nonzero() == 0
            assert (features[:, 3:, 1] > 0).all()
            torch.testing.assert_close(features[:, :3], images.float().transpose(1, 2) / 255)
            maps = torch.full((len(images), 32, 6, 10), .01)
            for b, first in enumerate(images[:, 0, 0, 0, 0].tolist()):
                seen.append(first)
                maps[b, :, 3, 2] = (first + 50) / 100
            return _prediction(maps, candidate_config)

    module = BallDetectionModule(replace(make_x3d_ball_config(tmp_path), batch_size=batch_size))
    predictor = Predictor()
    uv, scores, evidence = module._predict_video(SourceVideo("cam", tmp_path / "unused", "hash", 69, 30., 43, 31), predictor)
    assert seen == [0, 16, 32, 37]
    # Independent explicit owner intervals, including a centre-distance tie and tail.
    expected: NDArray[np.int64] = np.repeat([0, 16, 32, 37], [24, 16, 11, 18])
    np.testing.assert_array_equal(evidence.selected_window_start, expected)
    np.testing.assert_array_equal(evidence.selected_time_index, np.arange(69) - expected)
    np.testing.assert_allclose(scores, (expected + 50) / 100)
    np.testing.assert_allclose(uv, np.tile([2 / 9, 3 / 5], (69, 1)))
    np.testing.assert_allclose(evidence.candidate_uv_px[:, 0], np.tile([2 / 9 * 42, 3 / 5 * 30], (69, 1)))
    np.testing.assert_array_equal(evidence.candidate_scores[:, 0], scores)
