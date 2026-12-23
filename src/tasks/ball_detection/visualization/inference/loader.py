"""Review UI metadata around the shared inference-only ball checkpoint loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from src.tasks.ball_detection.checkpoints.heatmap import (
    BallInferenceCheckpointError,
    load_ball_checkpoint,
)
from src.tasks.ball_detection.model_io.adapters import BallModelIOAdapter
from src.tasks.ball_detection.model_io.normalization import (
    IDENTITY_NORMALIZATION,
    BallImageNormalization,
)
from src.tasks.ball_detection.visualization.review.checkpoints import (
    MINIMUM_FRAMES_BY_MODEL,
)
from src.utils.device import resolve_device


@dataclass(frozen=True, slots=True)
class LoadedBallModel:
    """One constructed, weight-restored model bound to its I/O adapter."""

    model: nn.Module
    adapter: BallModelIOAdapter
    device: torch.device
    model_name: str
    num_frames: int
    minimum_frames: int
    image_size_hw: tuple[int, int]
    image_normalization: BallImageNormalization = IDENTITY_NORMALIZATION


def load_ball_model(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device,
) -> LoadedBallModel:
    """Build the checkpoint's architecture and restore its weights strictly."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    location = f"Ball detection checkpoint {path}"

    loaded = load_ball_checkpoint(path)
    bound = loaded.model_io
    adapter = bound.adapter
    if not isinstance(adapter, BallModelIOAdapter):
        raise BallInferenceCheckpointError(
            f"{location}: checkpoint does not contain a ball model-I/O adapter."
        )
    model_name = adapter.spec.model_name
    minimum_frames = MINIMUM_FRAMES_BY_MODEL.get(model_name, adapter.minimum_frames)
    if adapter.minimum_frames != minimum_frames:
        raise BallInferenceCheckpointError(
            f"{location}: adapter minimum_frames={adapter.minimum_frames} disagrees "
            f"with the review catalog value {minimum_frames} for {model_name!r}."
        )
    num_frames = adapter.spec.configured_frames
    if num_frames < minimum_frames:
        raise BallInferenceCheckpointError(
            f"{location}: {model_name} requires at least {minimum_frames} frames, "
            f"but the checkpoint declares model.num_frames={num_frames}."
        )

    resolved = resolve_device(device)
    bound.model.to(resolved)
    bound.model.eval()
    return LoadedBallModel(
        model=bound.model,
        adapter=adapter,
        device=resolved,
        model_name=model_name,
        num_frames=num_frames,
        minimum_frames=minimum_frames,
        image_size_hw=loaded.image_size_hw,
        image_normalization=loaded.image_normalization,
    )


__all__ = [
    "LoadedBallModel",
    "load_ball_model",
]
