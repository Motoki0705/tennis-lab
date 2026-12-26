"""Numbered video tiles that follow the ball, for one question to a person or an AI."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Any, TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray

from .lens import Array

Image: TypeAlias = NDArray[np.uint8]


@dataclass(frozen=True)
class Layout:
    side: int  # source pixels across one tile
    tile: int = 256
    cols: int = 6
    aspect: float = 1.0  # height of a tile / its width

    def size(self, width: int) -> tuple[int, int]:
        return width, round(width * self.aspect)


def follow_ball(uv: Array) -> Array:
    """Ball centres of one camera with gaps filled. Only to place a crop."""
    seen = np.flatnonzero(np.isfinite(uv).all(1))
    if not len(seen):
        raise ValueError("The camera never sees the ball")
    frames = np.arange(len(uv))
    return np.stack([np.interp(frames, seen, uv[seen, k]) for k in range(2)], 1)


def read_frames(path: Path, frames: Sequence[int]) -> dict[int, Image]:
    """Decode from the start: seeking is not exact in every file."""
    wanted, result = set(frames), {}
    video = cv2.VideoCapture(str(path))
    try:
        for i in range(max(wanted) + 1):
            if not video.grab():
                raise ValueError(f"{path}: missing frame {i}")
            if i in wanted:
                ok, image = video.retrieve()
                if not ok:
                    raise ValueError(f"{path}: cannot decode frame {i}")
                result[i] = np.asarray(image, np.uint8)
    finally:
        video.release()
    return result


def crop(image: Image, centre: Array, layout: Layout) -> Image:
    """A box around ``centre``. Parts outside of the image stay black."""
    w, h = layout.size(layout.side)
    x, y = np.rint(centre - np.array([w, h]) / 2).astype(int)
    height, width = image.shape[:2]
    tile: Image = np.zeros((h, w, 3), np.uint8)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, width), min(y + h, height)
    if x0 < x1 and y0 < y1:
        tile[y0 - y : y1 - y, x0 - x : x1 - x] = image[y0:y1, x0:x1]
    mode = cv2.INTER_CUBIC if layout.tile > w else cv2.INTER_AREA
    size = layout.size(layout.tile)
    return np.asarray(cv2.resize(tile, size, interpolation=mode), np.uint8)


def sheet(
    images: Sequence[Image],
    centres: Array,
    labels: Sequence[str],
    layout: Layout,
    highlight: int | None = None,
) -> Image:
    """One tile per frame in reading order."""
    if not len(images) == len(centres) == len(labels):
        raise ValueError("Expected one centre and one label per frame")
    (w, h), cols = layout.size(layout.tile), min(layout.cols, len(images))
    result: Image = np.zeros((ceil(len(images) / cols) * h, cols * w, 3), np.uint8)
    for i, (image, centre, label) in enumerate(
        zip(images, centres, labels, strict=True)
    ):
        tile = crop(image, centre, layout)
        for color, width in (((0, 0, 0), 4), ((255, 255, 255), 1)):
            cv2.putText(
                tile,
                label,
                (6, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.78,
                color,
                width,
                cv2.LINE_AA,
            )
        if i == highlight:
            cv2.rectangle(tile, (2, 2), (w - 3, h - 3), (0, 215, 255), 4)
        row, col = divmod(i, cols)
        result[row * h : (row + 1) * h, col * w : (col + 1) * w] = tile
    return result


def save(path: Path, image: Image, frames: Sequence[int], layout: Layout) -> Any:
    """The page needs the frame of each tile to turn a click into an answer."""
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 85]):
        raise OSError(path)
    return dict(
        width=image.shape[1],
        height=image.shape[0],
        cols=min(layout.cols, len(frames)),
        tw=layout.size(layout.tile)[0],
        th=layout.size(layout.tile)[1],
        frames=list(frames),
    )
