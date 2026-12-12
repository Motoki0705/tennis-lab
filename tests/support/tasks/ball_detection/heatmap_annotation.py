"""Small CPU fixtures for annotation with a frozen ConvNeXt model."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

from src.tasks.ball_detection.annotation.contracts import (
    ConvNeXtCheckpointSpec,
    InferenceConfig,
)

if TYPE_CHECKING:
    from torch import Tensor


def inference(*, jpeg: bool = False) -> InferenceConfig:
    return InferenceConfig(
        stride=4,
        device="cpu",
        score_threshold=0.5,
        subpixel_refine=False,
        decode="opencv_jpeg_rgb24_native" if jpeg else "pyav_rgb24_native",
    )


def checkpoint_spec() -> ConvNeXtCheckpointSpec:
    return ConvNeXtCheckpointSpec(
        model_type="conv_next_unet",
        input_channels=2,
        num_frames=8,
        image_size=(32, 48),
        normalize_imagenet=True,
        checkpoint_weights_only=True,
    )


class SpyPredictor:
    loads = 0
    calls: list[Tensor] = []

    def __init__(self, *_args: object) -> None:
        type(self).loads += 1

    def predict(self, images: Tensor) -> SimpleNamespace:
        import torch

        assert images.shape == (1, 8, 3, 32, 48) and images.dtype == torch.float32
        type(self).calls.append(images.clone())
        # Encode local time in the horizontal coordinate to expose window ownership.
        x = torch.arange(8).float() / 7
        return SimpleNamespace(
            coords=torch.stack((x, torch.ones_like(x)), dim=-1)[None],
            confidence=torch.tensor([[0.5, 0.125] * 4]),
        )
