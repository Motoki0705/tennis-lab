"""Data interfaces for ball detection."""

from typing import Any

from src.tasks.ball_detection.configuration import validate_data
from src.tasks.ball_detection.data.augmentation.spatial import (
    BallDetectionAugmentation,
)
from src.tasks.ball_detection.data.datamodule import BallDataModule
from src.tasks.ball_detection.data.dataset import (
    BallDetectionDataset,
    WindowFrame,
    WindowFrames,
)
from src.tasks.ball_detection.data.sequences import SequenceDataset
from src.tasks.ball_detection.data.types import (
    BallDetectionBatch,
    BallDetectionSample,
    FrameLabel,
)


def build_ball_detection_datamodule(config: Any) -> BallDataModule:
    """Build the selected ball datasets DataModule."""
    validate_data(config)
    return BallDataModule(config)


__all__ = [
    "BallDetectionAugmentation",
    "BallDetectionBatch",
    "BallDetectionDataset",
    "BallDetectionSample",
    "BallDataModule",
    "SequenceDataset",
    "FrameLabel",
    "WindowFrame",
    "WindowFrames",
    "build_ball_detection_datamodule",
]
