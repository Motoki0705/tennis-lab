"""Data interfaces for ball detection."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.tasks.ball_detection.configuration import validate_data
from src.tasks.ball_detection.data.augmentation.spatial import (
    BallDetectionAugmentation,
)
from src.tasks.ball_detection.data.dataset import (
    BallDetectionDataset,
    WindowFrame,
    WindowFrames,
)
from src.tasks.ball_detection.data.types import (
    BallDetectionBatch,
    BallDetectionSample,
    FrameLabel,
)

if TYPE_CHECKING:
    from src.tasks.ball_detection.data.store_datamodule import BallStoreDataModule


def build_ball_detection_datamodule(config: Any) -> BallStoreDataModule:
    """Build the unified ball frame store DataModule."""
    from src.tasks.ball_detection.data.store_datamodule import BallStoreDataModule

    validate_data(config)
    return BallStoreDataModule(config)


__all__ = [
    "BallDetectionAugmentation",
    "BallDetectionBatch",
    "BallDetectionDataset",
    "BallDetectionSample",
    "FrameLabel",
    "WindowFrame",
    "WindowFrames",
    "build_ball_detection_datamodule",
]
