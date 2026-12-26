"""Where source pixels, heatmap cells and 30 Hz frame pairs meet.

Pixel and cell centres are integers in both images. The features come from a
resize of the complete image, so cell ``i`` of a ``W``-wide heatmap covers the
source columns ``[i, i + 1) * 1920 / W``. The heatmap objective and the peak
helpers of ``src.utils.data.heatmaps`` address the same cells by
``uv = cell / (size - 1)``.
"""

from __future__ import annotations

from typing import Any, TypeVar

import numpy as np
from numpy.typing import NDArray

from src.tasks.ball_detection.evaluation.top_point.cases import SOURCE_SIZE

PAIR = 2  # V-JEPA merges two consecutive 30 Hz frames into one time step.
Size = tuple[int, int]  # rows, columns
Scalar = TypeVar("Scalar", bound=np.generic)


def _sizes(heatmap: Size) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    cells = np.array(heatmap[::-1], np.float64)
    return cells, cells / SOURCE_SIZE


def inside_image(xy: NDArray[np.floating[Any]]) -> NDArray[np.bool_]:
    """Points on a source pixel. NaN, the mark of a missing point, is outside."""
    inside: NDArray[np.bool_] = np.all((xy >= -0.5) & (xy < np.array(SOURCE_SIZE) - 0.5), axis=-1)
    return inside


def source_to_uv(xy: NDArray[np.floating[Any]], heatmap: Size) -> NDArray[np.float64]:
    """Points within half a cell of the image border move to the border cell's centre."""
    cells, scale = _sizes(heatmap)
    uv: NDArray[np.float64] = (((xy + 0.5) * scale - 0.5) / (cells - 1)).clip(0, 1)
    return uv


def uv_to_source(uv: NDArray[np.floating[Any]], heatmap: Size) -> NDArray[np.float64]:
    cells, scale = _sizes(heatmap)
    xy: NDArray[np.float64] = (uv * (cells - 1) + 0.5) / scale - 0.5
    return xy


def pair_count(frames: int) -> int:
    return (frames + PAIR - 1) // PAIR


def to_pairs(values: NDArray[Scalar], fill: Any) -> NDArray[Scalar]:
    """``[N, ...]`` to ``[T, 2, ...]``. An odd last frame is alone; its partner is ``fill``."""
    frames = len(values)
    paired = np.full((pair_count(frames) * PAIR, *values.shape[1:]), fill, values.dtype)
    paired[:frames] = values
    return paired.reshape(-1, PAIR, *values.shape[1:])


def from_pairs(values: NDArray[Scalar], frames: int) -> NDArray[Scalar]:
    """The inverse of ``to_pairs``; it drops what was predicted for a missing partner."""
    if pair_count(frames) != len(values):
        raise ValueError(f"{len(values)} pairs cannot hold {frames} frames")
    return values.reshape(-1, *values.shape[2:])[:frames]
