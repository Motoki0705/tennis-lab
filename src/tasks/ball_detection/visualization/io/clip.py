"""Clip IO helpers for ball-detection visualization.

Loads a clip from the selected ball dataset into the preprocessed tensors
consumed by inference and the original RGB frames used for rendering.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from pathlib import Path

import cv2
import torch

from src.tasks.ball_detection.data.augmentation.spatial import (
    normalize_tensor_images_imagenet,
)
from src.tasks.ball_detection.data.datasets.reader import open_dataset


@dataclass(frozen=True)
class ClipSequence:
    """Loaded and preprocessed clip data for inference and rendering."""

    frame_names: tuple[str, ...]
    render_frames_rgb: tuple[torch.Tensor, ...]
    model_images: torch.Tensor
    source_fps: float


def load_clip_sequence(
    *,
    dataset_dir: Path,
    clip_id: str,
    sequence_length: int,
    image_size_hw: tuple[int, int],
    max_frames: int | None,
    normalize_imagenet: bool,
    imagenet_mean: tuple[float, float, float],
    imagenet_std: tuple[float, float, float],
    render_width: int | None = None,
    start_frame: int = 0,
) -> ClipSequence:
    """Load and preprocess a stored clip for visualization.

    Args:
        dataset_dir: Absolute path of a source dataset.
        clip_id: Exact clip_id from its metadata.
        sequence_length: Model temporal window length (``model.num_frames``).
        image_size_hw: Target ``(height, width)`` for model images.
        max_frames: Optional cap on the number of frames.
        normalize_imagenet: Whether to ImageNet-normalize model images.
        imagenet_mean: ImageNet mean (used when normalizing).
        imagenet_std: ImageNet std (used when normalizing).
        render_width: Resize stored images to this width, preserving aspect ratio.
            ``None`` keeps render frames at the model input size.
        start_frame: Zero-based first frame of the selected contiguous interval.
            ``max_frames`` caps the number of frames after this position.

    Returns:
        A :class:`ClipSequence` with render frames and model images.
    """
    if render_width is not None and render_width <= 0:
        raise ValueError("render_width must be positive when set")
    if start_frame < 0:
        raise ValueError("start_frame must be nonnegative")
    store = open_dataset(dataset_dir)
    clip = store.metadata(clip_id)
    source_fps = float(Fraction(clip.fps))
    if not isfinite(source_fps) or source_fps <= 0:
        raise ValueError(f"Clip {clip_id} has invalid source fps: {clip.fps}")
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be positive")
    camera = store.read_clip(clip_id)
    rows = range(len(camera))
    if start_frame >= len(rows):
        raise ValueError(f"start_frame {start_frame} is outside clip {clip_id} ({len(rows)} frames)")
    rows = rows[start_frame:]
    if max_frames is not None:
        rows = rows[:max_frames]
    if len(rows) < sequence_length:
        raise ValueError(f"Clip {clip_id} has only {len(rows)} frames for window {sequence_length}")

    store.verify_shard(clip_id)
    image_height, image_width = image_size_hw
    render_frames_rgb: list[torch.Tensor] = []
    model_frames: list[torch.Tensor] = []
    frame_names: list[str] = []

    for row in rows:
        frame_rgb = cv2.cvtColor(camera[row].image.read_bgr(), cv2.COLOR_BGR2RGB)
        resized_rgb = cv2.resize(
            frame_rgb,
            (image_width, image_height),
            interpolation=cv2.INTER_LINEAR,
        )

        if render_width is None:
            render_rgb = resized_rgb
        else:
            stored_height, stored_width = frame_rgb.shape[:2]
            render_height = max(1, round(stored_height * render_width / stored_width))
            render_rgb = cv2.resize(
                frame_rgb,
                (render_width, render_height),
                interpolation=cv2.INTER_LINEAR,
            )
        render_frames_rgb.append(torch.from_numpy(render_rgb.copy()).to(torch.uint8))

        model_frame = (
            torch.from_numpy(resized_rgb.transpose(2, 0, 1)).to(torch.float32) / 255.0
        )
        model_frames.append(model_frame)

        frame_names.append(f"{clip_id}:{row}")

    model_images = torch.stack(model_frames, dim=0)
    if normalize_imagenet:
        model_images = normalize_tensor_images_imagenet(
            model_images,
            mean=imagenet_mean,
            std=imagenet_std,
        )

    return ClipSequence(
        frame_names=tuple(frame_names),
        render_frames_rgb=tuple(render_frames_rgb),
        model_images=model_images,
        source_fps=source_fps,
    )
