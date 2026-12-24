"""Results read from a resized image return to its source through the mapping that made it.

A wrong mapping is silent: both conventions give plausible pixels that differ by
half a resized pixel (1.4 source pixels for 1920 -> 512). The checks therefore
measure real resizers with a known blob instead of repeating the formula.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

from src.utils.geometry.image_size import ResizeMapping

SOURCE_HW = (360, 640)
RESIZED_HW = (96, 160)
SCALE = 0.25
CENTRE_XY = np.array([401.3, 118.6])


def _blob() -> NDArray[np.float32]:
    y, x = np.mgrid[: SOURCE_HW[0], : SOURCE_HW[1]]
    distance = (x - CENTRE_XY[0]) ** 2 + (y - CENTRE_XY[1]) ** 2
    return np.exp(-distance / (2 * 12.0**2)).astype(np.float32)


def _centroid(image: NDArray[np.floating]) -> NDArray[np.float64]:
    y, x = np.mgrid[: image.shape[0], : image.shape[1]]
    return np.array([(image * x).sum(), (image * y).sum()]) / image.sum()


def _to_source(mapping: ResizeMapping, xy: NDArray[np.float64]) -> NDArray[np.float64]:
    return xy * mapping.scale_xy + mapping.offset_xy


@pytest.mark.parametrize("library", ["cv2", "pil"])
def test_edge_aligned_mapping_inverts_library_resizes(library: str) -> None:
    height, width = RESIZED_HW
    resized = (
        cv2.resize(_blob(), (width, height), interpolation=cv2.INTER_AREA)
        if library == "cv2"
        else np.asarray(Image.fromarray(_blob()).resize((width, height), Image.Resampling.BILINEAR))
    )
    mapping = ResizeMapping.edge_aligned(source_size_hw=SOURCE_HW, resized_size_hw=RESIZED_HW)
    np.testing.assert_allclose(_to_source(mapping, _centroid(resized)), CENTRE_XY, atol=0.05)


def test_scaling_warp_needs_the_first_pixel_mapping() -> None:
    size = (int(SOURCE_HW[1] * SCALE), int(SOURCE_HW[0] * SCALE))
    warped = cv2.warpPerspective(_blob(), np.diag([SCALE, SCALE, 1.0]), size)
    found = _centroid(warped)
    np.testing.assert_allclose(
        _to_source(ResizeMapping((1 / SCALE, 1 / SCALE)), found), CENTRE_XY, atol=0.05)
    # The other convention is off by half a resized pixel, 0.5 * (4 - 1) here.
    edges = ResizeMapping.edge_aligned(source_size_hw=SOURCE_HW, resized_size_hw=size[::-1])
    np.testing.assert_allclose(_to_source(edges, found) - CENTRE_XY, 1.5, atol=0.05)


@pytest.mark.parametrize("source_size_hw", [(75, 130), (9, 13)])
def test_edge_aligned_resample_equals_cv2_resize(source_size_hw: tuple[int, int]) -> None:
    values = np.random.default_rng(0).random((18, 32))
    mapping = ResizeMapping.edge_aligned(source_size_hw=source_size_hw, resized_size_hw=values.shape)
    np.testing.assert_allclose(
        mapping.resample(values, source_size_hw),
        cv2.resize(values, source_size_hw[::-1], interpolation=cv2.INTER_LINEAR),
        rtol=0, atol=1e-12,
    )


def test_resample_reads_each_source_pixel_at_its_own_map_position() -> None:
    # A ramp returns the sampled position itself, separately for unequal axes.
    mapping = ResizeMapping((4.0, 2.5), (0.5, -1.0))
    y, x = np.mgrid[:6, :8].astype(np.float64)
    source_x, source_y = np.arange(40.0), np.arange(20.0)
    np.testing.assert_allclose(
        mapping.resample(x, (20, 40)),
        np.tile(np.clip((source_x - 0.5) / 4.0, 0, 7), (20, 1)), atol=1e-12)
    np.testing.assert_allclose(
        mapping.resample(y, (20, 40)),
        np.tile(np.clip((source_y + 1.0) / 2.5, 0, 5)[:, None], (1, 40)), atol=1e-12)


@pytest.mark.parametrize("scale,offset", [((0.0, 1.0), (0.0, 0.0)), ((1.0, -2.0), (0.0, 0.0)),
                                          ((1.0, np.nan), (0.0, 0.0)), ((1.0, 1.0), (np.inf, 0.0))])
def test_unusable_mappings_are_rejected(scale: tuple[float, float], offset: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="resize mapping"):
        ResizeMapping(scale, offset)
