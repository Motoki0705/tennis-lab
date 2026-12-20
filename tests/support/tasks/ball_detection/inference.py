from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from src.tasks.ball_detection.visualization.inference.service import (
    DetectionService,
)


def build_service(
    tmp_path: Path,
    *,
    make_clip_dataset: Callable[..., Path],
    make_tiny_checkpoint: Callable[..., Path],
    clips: int = 2,
    frames: int = 6,
    num_frames: int = 2,
) -> DetectionService:
    data_root = tmp_path / "data"
    make_clip_dataset(data_root / "ball_detection" / "web", clips=clips, frames=frames)
    make_tiny_checkpoint(
        tmp_path / "outputs" / "ball_detection" / "run-local.ckpt", num_frames=num_frames
    )
    return DetectionService(
        tmp_path,
        data_root=data_root,
        outputs_root=tmp_path / "outputs" / "ball_detection",
        checkpoints_root=tmp_path / "ckpt" / "ball_detection",
    )
