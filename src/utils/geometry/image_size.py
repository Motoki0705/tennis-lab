"""Image-size arithmetic shared by resize transforms and inference preprocessing.

Consolidates the "resize so the short side matches, then floor both sides to a
multiple of 8" integer math that was duplicated across the court-detection
resize transforms and :func:`preprocess_court_image`. :class:`ResizeMapping`
returns what a model reads from a resized image to the pixels of its source.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import affine_transform

__all__ = ["ResizeMapping", "resize_short_side_aligned"]


@dataclass(frozen=True)
class ResizeMapping:
    """Where the pixels of a resized image lie in its source image.

    ``source = scale * resized + offset`` on each axis, with pixel centres at
    integer coordinates. The image sizes alone do not determine it: ``cv2.resize``
    and ``PIL.Image.resize`` align the outer edges of the two images, whereas a
    warp by ``diag(s, s, 1)`` aligns the centres of their first pixels. The two
    differ by ``0.5 * (1 / s - 1)`` source pixels, so keypoints and dense maps of
    one image must all return through the mapping that made that image.
    """

    scale_xy: tuple[float, float]
    offset_xy: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        if not np.isfinite((*self.scale_xy, *self.offset_xy)).all() or min(self.scale_xy) <= 0:
            raise ValueError("A resize mapping needs finite offsets and positive finite scales")

    @classmethod
    def edge_aligned(
        cls, *, source_size_hw: tuple[int, int], resized_size_hw: tuple[int, int]
    ) -> ResizeMapping:
        """The mapping of ``cv2.resize`` and ``PIL.Image.resize``."""
        scale_y, scale_x = (
            source / resized
            for source, resized in zip(source_size_hw, resized_size_hw, strict=True)
        )
        return cls((scale_x, scale_y), (0.5 * scale_x - 0.5, 0.5 * scale_y - 0.5))

    def resample(
        self, values: NDArray[np.floating], source_size_hw: tuple[int, int]
    ) -> NDArray[np.float64]:
        """Bilinear value of a ``(h, w)`` resized-grid map at every source pixel.

        Source pixels beyond the outermost map centres take the border value.
        """
        scale = np.array(self.scale_xy[::-1], np.float64)
        offset = np.array(self.offset_xy[::-1], np.float64)
        return np.asarray(
            affine_transform(
                np.asarray(values, np.float64), 1 / scale, offset=-offset / scale,
                output_shape=source_size_hw, order=1, mode="nearest",
            ),
            np.float64,
        )


def resize_short_side_aligned(
    width: int,
    height: int,
    short_side: int,
    *,
    align: int = 8,
) -> tuple[int, int]:
    """Return ``(new_width, new_height)`` with the short side set to ``short_side``.

    The long side is scaled to preserve aspect ratio (``round``), then **both**
    sides are floored to a multiple of ``align``.  This reproduces the exact
    arithmetic previously copy-pasted across resize transforms::

        if height <= width:
            new_h = short_side; new_w = round(width * new_h / height)
        else:
            new_w = short_side; new_h = round(height * new_w / width)
        new_h = (new_h // align) * align
        new_w = (new_w // align) * align

    Args:
        width: Original image width in pixels.
        height: Original image height in pixels.
        short_side: Target length of the shorter side (before alignment).
        align: Both output sides are floored to a multiple of this value.

    Returns:
        Tuple ``(new_width, new_height)``.
    """
    if height <= width:
        new_h = short_side
        new_w = int(round(width * new_h / height))
    else:
        new_w = short_side
        new_h = int(round(height * new_w / width))
    new_h = (new_h // align) * align
    new_w = (new_w // align) * align
    return new_w, new_h
