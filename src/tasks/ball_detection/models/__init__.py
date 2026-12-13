"""Ball-detector model implementations."""

from __future__ import annotations

from src.tasks.ball_detection.models.conv_next_unet import ConvNeXtUNet
from src.tasks.ball_detection.models.discriminators import (
    build_ball_detection_discriminator,
)

__all__ = [
    "ConvNeXtUNet",
    "build_ball_detection_discriminator",
]
