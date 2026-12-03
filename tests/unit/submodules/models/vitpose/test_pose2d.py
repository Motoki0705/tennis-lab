"""Contract tests for top-down ViTPose over one completed local track."""

from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

import src.submodules.models.vitpose.pose2d as pose2d_module
from src.submodules.configuration import ViTPoseHeadConfig
from src.submodules.models.tracker.common import TrackResult
from src.submodules.models.vitpose.pose2d import (
    Pose2DFrameSequenceRequest,
    Pose2DRequest,
    ViTPosePose2D,
)
from src.submodules.vendor.gvhmr.hmr2.preproc import get_batch
from src.utils.video import reader as video_reader
from src.utils.video.reader import FramePacket


class _FakePose(torch.nn.Module):
    def __init__(self, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.batch_shapes: list[tuple[int, ...]] = []
        self.dtype = dtype

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        assert torch.is_autocast_enabled(images.device.type) == (self.dtype == torch.bfloat16)
        self.batch_shapes.append(tuple(images.shape))
        return torch.zeros(
            (images.shape[0], 17, 64, 48),
            dtype=self.dtype,
            device=images.device,
        )


def _head_config() -> ViTPoseHeadConfig:
    return ViTPoseHeadConfig(
        in_channels=8,
        out_channels=17,
        num_deconv_layers=0,
        num_deconv_filters=(),
        num_deconv_kernels=(),
        final_conv_kernel=1,
        num_conv_layers=0,
        num_conv_kernels=(),
    )


@pytest.mark.parametrize("precision", ["float32", "bfloat16", "bf16"])
def test_vitpose_consumes_one_completed_track_and_returns_unidentified_coco17(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    precision,
) -> None:
    completed_track = TrackResult(
        tracks={
            7: torch.tensor(
                [
                    [40.0, 20.0, 80.0, 100.0],
                    [42.0, 22.0, 82.0, 102.0],
                    [44.0, 24.0, 84.0, 104.0],
                ]
            )
        },
        num_frames=3,
    )
    completed_boxes = completed_track.bbx_xys(7, base_enlarge=1.0)
    video_path = tmp_path / "camera-near.mp4"
    decoder_calls: list[tuple[NDArray[np.float32], NDArray[np.float32]]] = []

    def frames(path: Path | str, *, max_frames: int) -> Iterator[FramePacket[NDArray[np.uint8]]]:
        assert Path(path) == video_path and max_frames == len(completed_boxes)
        for index in range(max_frames):
            yield FramePacket(index, np.zeros((50, 70, 3), np.uint8), (70, 50))

    def _fake_keypoints_from_heatmaps(
        *,
        heatmaps: NDArray[np.float32],
        center: NDArray[np.float32],
        scale: NDArray[np.float32],
        use_udp: bool,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        assert heatmaps.shape[1:] == (17, 64, 48)
        assert heatmaps.dtype == np.float32
        assert use_udp
        decoder_calls.append((center.copy(), scale.copy()))
        predictions = np.repeat(center[:, None, :], 17, axis=1)
        predictions[..., 0] += np.arange(17, dtype=np.float32)
        confidence = np.full(
            (center.shape[0], 17, 1),
            0.75,
            dtype=np.float32,
        )
        return predictions.astype(np.float32), confidence

    monkeypatch.setattr(video_reader, "OpenCVVideoFrameReader", frames)
    monkeypatch.setattr(
        pose2d_module,
        "keypoints_from_heatmaps",
        _fake_keypoints_from_heatmaps,
    )
    fake_pose = _FakePose(torch.bfloat16 if precision in {"bf16", "bfloat16"} else torch.float32)
    model = ViTPosePose2D(
        checkpoint=tmp_path / "unused.ckpt",
        device="cpu",
        flip_test=False,
        batch_size=2,
        head_config=_head_config(),
        precision=precision,
    )
    model._pose = fake_pose
    model._loaded = True
    request = Pose2DRequest(video_path=video_path, bbx_xys=completed_boxes)

    result = model.predict(request)

    assert fake_pose.batch_shapes == [(2, 3, 256, 192), (1, 3, 256, 192)]
    assert result.keypoints.shape == (3, 17, 3)
    assert result.keypoints.dtype == torch.float32
    torch.testing.assert_close(result.keypoints[:, 0, :2], completed_boxes[:, :2])
    torch.testing.assert_close(result.keypoints[..., 2], torch.full((3, 17), 0.75))
    assert [call[0].shape for call in decoder_calls] == [(2, 2), (1, 2)]
    assert set(vars(request)) == {"video_path", "bbx_xys", "frame_indices"}
    assert request.frame_indices is None
    assert set(vars(result)) == {"keypoints"}


def test_vitpose_frame_sequence_shares_udp_and_batches_multiple_people(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Real crop and UDP paths, deterministic heatmap head; no video or weights.
    class PeakPose(torch.nn.Module):
        def forward(self, images: torch.Tensor) -> torch.Tensor:
            result = torch.zeros(len(images), 17, 64, 48)
            result[:, :, 31, 23] = 0.8
            return result

    def no_video(*args, **kwargs):
        raise AssertionError("An image request attempted video decoding")

    monkeypatch.setattr(pose2d_module, "iter_video_crop_batches", no_video)
    monkeypatch.setattr(pose2d_module, "iter_person_crops", no_video)
    boxes = torch.tensor([[20., 24., 18.], [42., 24., 20.], [22., 24., 18.]])
    indices = torch.tensor([0, 0, 2])
    decoded: list[int] = []

    def frames():
        for index in range(5):
            decoded.append(index)
            yield index, np.full((48, 64, 3), 25 * index, np.uint8)

    model = ViTPosePose2D(tmp_path / "absent.ckpt", device="cpu", flip_test=True,
                         batch_size=2, head_config=_head_config())
    model._pose, model._loaded = PeakPose(), True
    result = model.predict(Pose2DFrameSequenceRequest(frames(), boxes, indices)).keypoints
    assert result.shape == (3, 17, 3) and result.dtype == torch.float32
    assert decoded == [0, 1, 2]
    assert bool(torch.isfinite(result).all())
    # Source-pixel decoding respects each person's box, including repeated IDs.
    torch.testing.assert_close(result[2, :, :2] - result[0, :, :2], torch.tensor([2., 0.]).expand(17, 2))
    assert bool((result[1, :, 0] > result[0, :, 0]).all())
    model.batch_size = 1
    other = model.predict(Pose2DFrameSequenceRequest(frames(), boxes, indices)).keypoints
    torch.testing.assert_close(result, other, rtol=0, atol=0)


def test_vitpose_batch_progress_can_be_disabled_without_changing_prediction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    class Network(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.batch_sizes: list[int] = []

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            self.batch_sizes.append(len(images))
            return torch.zeros((len(images), 17, 1, 1))

    def frames(path: Path | str, *, max_frames: int) -> Iterator[FramePacket[NDArray[np.uint8]]]:
        for index in range(max_frames):
            yield FramePacket(index, np.zeros((50, 70, 3), np.uint8), (70, 50))

    def decode(*, heatmaps, center, scale, use_udp):
        return np.repeat(center[:, None, :], 17, axis=1), np.full((len(center), 17, 1), .75, np.float32)

    monkeypatch.setattr(video_reader, 'OpenCVVideoFrameReader', frames)
    monkeypatch.setattr(pose2d_module, 'keypoints_from_heatmaps', decode)
    boxes = torch.tensor([[20., 30., 10.], [50., 40., 20.]])
    request = Pose2DRequest(tmp_path / 'unused.mp4', boxes)

    def predict(**options):
        model = ViTPosePose2D(tmp_path / 'unused.ckpt', device='cpu', flip_test=False,
                             batch_size=1, head_config=_head_config(), **options)
        network = Network()
        model._pose, model._loaded = network, True
        return model.predict(request).keypoints, network.batch_sizes

    visible, visible_batches = predict()
    assert 'ViTPose:' in capsys.readouterr().err
    silent, silent_batches = predict(show_progress=False)
    assert capsys.readouterr().err == ''
    assert visible_batches == silent_batches == [1, 1]
    torch.testing.assert_close(visible, silent, rtol=0, atol=0)
    torch.testing.assert_close(silent[:, 0, :2], boxes[:, :2], rtol=0, atol=0)


def test_dense_crop_batches_decode_lazily_and_match_legacy_preprocessing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "track.mp4"
    boxes = torch.tensor([
        [20.00000013, 18.75, 30.125], [21.25, 17.375, 24.0625],
        [23.5, 16.75, 1750.1], [22.75, 17., 28.75], [24.3, 18.7, 25.3],
    ], dtype=torch.float64)
    decoded = []
    y, x = np.indices((39, 53))

    def frames(video: Path | str, *, max_frames: int) -> Iterator[FramePacket[NDArray[np.uint8]]]:
        assert Path(video) == path and max_frames == len(boxes)
        for i in range(max_frames):
            decoded.append(i)
            bgr = np.stack((2 * x + 3 * y + i, 4 * x + i, 5 * y + 2 * i), axis=-1).astype(np.uint8)
            yield FramePacket(i, bgr, (53, 39))

    monkeypatch.setattr(video_reader, "OpenCVVideoFrameReader", frames)
    expected_pixels, expected_boxes = get_batch(str(path), boxes)
    assert decoded == [0, 1, 2, 3, 4]
    decoded.clear()
    model = ViTPosePose2D(tmp_path / "unused.ckpt", device="cpu", flip_test=False,
                         batch_size=2, head_config=_head_config())

    with closing(model._crop_batches(Pose2DRequest(path, boxes))) as batches:
        first = next(batches)
        assert decoded == [0, 1]
        rows = [first, *batches]

    assert decoded == [0, 1, 2, 3, 4]
    assert [images.shape[0] for images, _ in rows] == [2, 2, 1]
    torch.testing.assert_close(torch.cat([images for images, _ in rows]), expected_pixels, rtol=0, atol=0)
    torch.testing.assert_close(torch.cat([used_boxes for _, used_boxes in rows]), expected_boxes, rtol=0, atol=0)
    torch.testing.assert_close(expected_boxes, boxes, rtol=0, atol=0)
