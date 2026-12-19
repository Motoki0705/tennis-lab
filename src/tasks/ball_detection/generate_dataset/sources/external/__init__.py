"""External table tennis and tennis releases -> one independent dataset each."""

from __future__ import annotations

from pathlib import Path

from src.tasks.ball_detection.data.datasets.contracts import (
    SOURCE_FILE,
    ClipMetadata,
    Split,
)
from src.tasks.ball_detection.data.datasets.writer import DatasetWriter

from .ball_yolo import BallYolo, ball_yolo_videos
from .common import write_videos
from .latte_mv import LatteMv, latte_mv_videos
from .tta import Tta, tta_videos
from .tthq import Tthq, tthq_videos

ExternalConfig = Tta | Tthq | BallYolo | LatteMv


def write_external(
    writer: DatasetWriter, config: ExternalConfig, root: Path
) -> list[tuple[ClipMetadata, Split]]:
    """Validate the release below ``root``, then write its source facts and every clip."""
    if isinstance(config, Tta):
        videos, source = tta_videos(config, root)
    elif isinstance(config, Tthq):
        videos, source = tthq_videos(config, root)
    elif isinstance(config, BallYolo):
        videos, source = ball_yolo_videos(config, root)
    else:
        videos, source = latte_mv_videos(config, root)
    writer.sidecar(SOURCE_FILE, source)
    records = write_videos(writer, videos, config, label=config.dataset)
    return [(clip, split) for clip, split in records]


__all__ = ["BallYolo", "ExternalConfig", "LatteMv", "Tta", "Tthq", "write_external"]
