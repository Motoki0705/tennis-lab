"""Multi-camera sampling and frame-tiling layouts for Event VLM inputs."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

VideoLayout = Literal["separate", "horizontal_3", "grid_2x2"]


def layout_for_camera_count(count: int) -> VideoLayout:
    """Return the canonical video layout for 1-4 cameras.

    - 1 or 2 cameras: separate video items (legacy behavior).
    - 3 cameras: 1x3 horizontal concatenation into a single video item.
    - 4 cameras: 2x2 grid concatenation into a single video item.
    """
    if count in (1, 2):
        return "separate"
    if count == 3:
        return "horizontal_3"
    if count == 4:
        return "grid_2x2"
    raise ValueError(f"Supported camera count is 1..4, got {count}")


def video_item_count(camera_count: int, layout: VideoLayout) -> int:
    """Return the number of video items emitted into the VLM chat prompt."""
    if layout == "separate":
        if camera_count < 1:
            raise ValueError("At least one camera is required")
        return camera_count
    if layout == "horizontal_3":
        if camera_count != 3:
            raise ValueError(
                f"horizontal_3 layout requires exactly 3 cameras, got {camera_count}"
            )
        return 1
    if layout == "grid_2x2":
        if camera_count != 4:
            raise ValueError(
                f"grid_2x2 layout requires exactly 4 cameras, got {camera_count}"
            )
        return 1
    raise ValueError(f"Unsupported video layout: {layout}")


def sample_cameras(
    available: Sequence[str],
    *,
    key: str,
    seed: int,
    min_cameras: int = 2,
    max_cameras: int = 4,
) -> tuple[tuple[str, ...], VideoLayout]:
    """Deterministically sample 2-4 cameras and return (camera_ids, layout)."""
    unique = tuple(dict.fromkeys(available))
    if len(unique) != len(available):
        raise ValueError("Duplicate camera IDs in available cameras")
    if min_cameras < 1 or max_cameras < min_cameras:
        raise ValueError(
            f"Invalid camera count bounds: min={min_cameras}, max={max_cameras}"
        )
    if max_cameras > len(unique):
        raise ValueError(
            f"max_cameras={max_cameras} exceeds available cameras ({len(unique)})"
        )
    digest = hashlib.sha256(f"{seed}\0{key}".encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    count = rng.randint(min_cameras, max_cameras)
    selected = tuple(rng.sample(unique, k=count))
    return selected, layout_for_camera_count(count)


def compose_multiview_frame(
    images: Sequence[Any], layout: VideoLayout
) -> tuple[np.ndarray, ...]:
    """Compose per-camera RGB frames (H, W, 3) according to the video layout."""
    arrays = [np.asarray(image, dtype=np.uint8) for image in images]
    if not arrays:
        raise ValueError("At least one camera frame is required")
    first_shape = arrays[0].shape
    if len(first_shape) != 3 or first_shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB frame, got {first_shape}")
    if any(arr.shape != first_shape for arr in arrays[1:]):
        raise ValueError("All camera frames must share the same (H, W, 3) shape")

    if layout == "separate":
        return tuple(arrays)
    if layout == "horizontal_3":
        if len(arrays) != 3:
            raise ValueError(
                f"horizontal_3 layout requires 3 camera frames, got {len(arrays)}"
            )
        return (np.concatenate(arrays, axis=1),)
    if layout == "grid_2x2":
        if len(arrays) != 4:
            raise ValueError(
                f"grid_2x2 layout requires 4 camera frames, got {len(arrays)}"
            )
        top = np.concatenate((arrays[0], arrays[1]), axis=1)
        bottom = np.concatenate((arrays[2], arrays[3]), axis=1)
        return (np.concatenate((top, bottom), axis=0),)
    raise ValueError(f"Unsupported video layout: {layout}")


def composed_frame_size(
    cell_size: tuple[int, int], layout: VideoLayout
) -> tuple[int, int]:
    """Return output (width, height) of each video item for the given layout."""
    width, height = cell_size
    if width < 1 or height < 1:
        raise ValueError(f"Invalid cell size: {cell_size}")
    if layout == "separate":
        return (width, height)
    if layout == "horizontal_3":
        return (width * 3, height)
    if layout == "grid_2x2":
        return (width * 2, height * 2)
    raise ValueError(f"Unsupported video layout: {layout}")


def describe_camera_layout(
    camera_ids: Sequence[str], layout: VideoLayout
) -> str:
    """Return a concise English prompt description of camera ordering/tiling."""
    video_item_count(len(camera_ids), layout)
    if layout == "separate":
        return f"The views are presented in this order ({', '.join(camera_ids)})."
    if layout == "horizontal_3":
        return (
            "The 3 views are tiled horizontally from left to right "
            f"({camera_ids[0]}, {camera_ids[1]}, {camera_ids[2]})."
        )
    if layout == "grid_2x2":
        return (
            "The 4 views are tiled in a 2x2 grid "
            f"(top-left: {camera_ids[0]}, top-right: {camera_ids[1]}, "
            f"bottom-left: {camera_ids[2]}, bottom-right: {camera_ids[3]})."
        )
    raise ValueError(f"Unsupported video layout: {layout}")
