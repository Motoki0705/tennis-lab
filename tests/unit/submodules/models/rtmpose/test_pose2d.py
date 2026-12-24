"""The RTMPose-X array contract is checked with asymmetric synthetic logits."""

from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from src.submodules.models import RTMPoseBoxSequenceRequest, RTMPoseXPose2D
from src.submodules.models.rtmpose import pose2d as rt


def test_native_box_rows_and_flip_preserve_raw_coco17_scores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = RTMPoseXPose2D(tmp_path / "model.pth", device="cpu", batch_size=2, show_progress=False)
    monkeypatch.setattr(model, "load", lambda: None)
    sizes: list[int] = []

    def forward(pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flip = len(sizes) % 2 == 1
        sizes.append(len(pixels))
        assert pixels.is_contiguous()
        np.testing.assert_allclose(pixels[0, :, 192, 144].numpy(),
                                   [2.1632845, -1.8606442, -1.71730], atol=1e-5)
        x = torch.full((len(pixels), 26, 576), -.25)
        y = torch.full((len(pixels), 26, 768), -.4)
        joint = 2 if flip else 1
        x[:, joint, 575 - 216 if flip else 216] = 2.4 if flip else 2.0
        y[:, joint, 384] = 1.6 if flip else 1.2
        x[:, 17, 0] = 10  # a Halpe-only joint
        y[:, 17, 0] = 10
        return x, y

    monkeypatch.setattr(model, "_forward", forward)
    frame: NDArray[np.uint8] = np.full((100, 100, 3), [5, 10, 250], dtype=np.uint8)
    request = RTMPoseBoxSequenceRequest(
        [(4, frame), (5, frame), (6, frame)],
        torch.tensor([[10., 10., 40., 50.], [40., 20., 70., 60.], [20., 20., 50., 60.]]),
        torch.tensor([4, 4, 6]),
    )
    keypoints = model.predict(request).keypoints.numpy()
    assert sizes == [2, 2, 1, 1]
    assert keypoints.shape == (3, 17, 3) and keypoints.dtype == np.float32
    np.testing.assert_allclose(keypoints[:, 1], [[20.3125, 30, 1.4], [50.3125, 40, 1.4], [30.3125, 40, 1.4]], atol=1e-6)
    np.testing.assert_allclose(keypoints[:, 2], np.tile([-1, -1, -.4], (3, 1)), atol=1e-6)


def test_submitted_bgr_crops_reach_the_network_as_normalized_rgb_planes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = RTMPoseXPose2D(tmp_path / "model.pth", device="cpu", batch_size=2, flip_test=False)
    monkeypatch.setattr(model, "load", lambda: None)
    crops = torch.zeros((2, 384, 288, 3), dtype=torch.uint8)
    crops[1, 5, 7] = torch.tensor([10, 20, 250])

    def forward(pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert pixels.is_contiguous() and pixels.shape == (2, 3, 384, 288)
        rgb = torch.tensor([(250 - 123.675) / 58.395, (20 - 116.28) / 57.12, (10 - 103.53) / 57.375])
        torch.testing.assert_close(pixels[1, :, 5, 7], rgb)
        black = torch.tensor([-123.675 / 58.395, -116.28 / 57.12, -103.53 / 57.375])
        torch.testing.assert_close(pixels[0, :, 5, 7], black)
        return torch.ones((2, 26, 576)), torch.ones((2, 26, 768))

    monkeypatch.setattr(model, "_forward", forward)
    with closing(model.submit_crops(crops, torch.tensor([[15., 20., 12., 16.], [115., 220., 24., 32.]]))) as pending:
        keypoints = pending.decode().keypoints
    torch.testing.assert_close(keypoints[:, 0], torch.tensor([[9., 12., 1.], [103., 204., 1.]]))
    with pytest.raises(ValueError, match="Invalid prepared RTMPose-X"):
        model.submit_crops(crops.permute(0, 3, 1, 2), torch.ones((2, 4)))


def test_rectangular_crop_rejects_missing_frame_instead_of_reordering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = RTMPoseXPose2D(tmp_path / "model.pth", device="cpu", batch_size=1, show_progress=False)
    monkeypatch.setattr(model, "load", lambda: None)
    frame: NDArray[np.uint8] = np.zeros((8, 8, 3), np.uint8)
    request = RTMPoseBoxSequenceRequest([(2, frame)], torch.tensor([[1., 1., 3., 5.]]), torch.tensor([1]))
    with pytest.raises(ValueError, match="Missing requested source frame 1"):
        model.predict(request)


def test_halpe_order_and_flip_are_checked_against_checkpoint_metadata() -> None:
    names = dict(enumerate(rt.HALPE_NAMES))
    rt._validate_halpe({"keypoint_id2name": names, "flip_indices": rt.HALPE_FLIP})
    names[1], names[2] = names[2], names[1]
    with pytest.raises(ValueError, match="Halpe26 names or flip indices"):
        rt._validate_halpe({"keypoint_id2name": names, "flip_indices": rt.HALPE_FLIP})


def test_missing_rtmpose_weights_are_reported_before_initializing_graph(tmp_path: Path) -> None:
    model = RTMPoseXPose2D(tmp_path / "model.pth", device="cpu", batch_size=2)
    with pytest.raises(FileNotFoundError, match="Required checkpoint"):
        model.load()
