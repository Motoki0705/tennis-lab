"""Unit tests for multi-camera sampling and frame-tiling layouts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.tasks.event_vlm.camera_layout import (
    compose_multiview_frame,
    composed_frame_size,
    describe_camera_layout,
    layout_for_camera_count,
    sample_cameras,
    video_item_count,
)


def test_layout_for_camera_count() -> None:
    assert layout_for_camera_count(1) == "separate"
    assert layout_for_camera_count(2) == "separate"
    assert layout_for_camera_count(3) == "horizontal_3"
    assert layout_for_camera_count(4) == "grid_2x2"
    with pytest.raises(ValueError):
        layout_for_camera_count(0)
    with pytest.raises(ValueError):
        layout_for_camera_count(5)


def test_sample_cameras_is_deterministic_and_covers_range() -> None:
    available = ("cam0", "cam1", "cam2", "cam3")
    seen_counts: set[int] = set()
    for idx in range(60):
        cams_a, layout_a = sample_cameras(
            available, key=f"q-{idx}", seed=3668, min_cameras=2, max_cameras=4
        )
        cams_b, layout_b = sample_cameras(
            available, key=f"q-{idx}", seed=3668, min_cameras=2, max_cameras=4
        )
        assert cams_a == cams_b
        assert layout_a == layout_b
        assert 2 <= len(cams_a) <= 4
        assert len(set(cams_a)) == len(cams_a)
        seen_counts.add(len(cams_a))
    assert seen_counts == {2, 3, 4}


def test_compose_multiview_frame_layouts() -> None:
    h, w = 8, 12
    c0: np.ndarray[Any, Any] = np.full((h, w, 3), 10, dtype=np.uint8)
    c1: np.ndarray[Any, Any] = np.full((h, w, 3), 20, dtype=np.uint8)
    c2: np.ndarray[Any, Any] = np.full((h, w, 3), 30, dtype=np.uint8)
    c3: np.ndarray[Any, Any] = np.full((h, w, 3), 40, dtype=np.uint8)

    # 2 cameras: separate (legacy)
    sep = compose_multiview_frame([c0, c1], "separate")
    assert len(sep) == 2
    assert sep[0].shape == (h, w, 3)
    assert np.all(sep[0] == 10) and np.all(sep[1] == 20)
    assert composed_frame_size((w, h), "separate") == (w, h)
    assert video_item_count(2, "separate") == 2

    # 3 cameras: 1x3 horizontal concatenation
    horiz = compose_multiview_frame([c0, c1, c2], "horizontal_3")
    assert len(horiz) == 1
    assert horiz[0].shape == (h, w * 3, 3)
    assert np.all(horiz[0][:, :w, :] == 10)
    assert np.all(horiz[0][:, w : 2 * w, :] == 20)
    assert np.all(horiz[0][:, 2 * w :, :] == 30)
    assert composed_frame_size((w, h), "horizontal_3") == (w * 3, h)
    assert video_item_count(3, "horizontal_3") == 1

    # 4 cameras: 2x2 grid concatenation
    grid = compose_multiview_frame([c0, c1, c2, c3], "grid_2x2")
    assert len(grid) == 1
    assert grid[0].shape == (h * 2, w * 2, 3)
    assert np.all(grid[0][:h, :w, :] == 10)
    assert np.all(grid[0][:h, w:, :] == 20)
    assert np.all(grid[0][h:, :w, :] == 30)
    assert np.all(grid[0][h:, w:, :] == 40)
    assert composed_frame_size((w, h), "grid_2x2") == (w * 2, h * 2)
    assert video_item_count(4, "grid_2x2") == 1


def test_compose_multiview_frame_rejects_mismatched_counts_and_shapes() -> None:
    c0: np.ndarray[Any, Any] = np.zeros((8, 12, 3), dtype=np.uint8)
    c1: np.ndarray[Any, Any] = np.zeros((8, 12, 3), dtype=np.uint8)
    bad: np.ndarray[Any, Any] = np.zeros((10, 12, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        compose_multiview_frame([c0, c1], "horizontal_3")
    with pytest.raises(ValueError):
        compose_multiview_frame([c0, c1], "grid_2x2")
    with pytest.raises(ValueError):
        compose_multiview_frame([c0, bad], "separate")


def test_describe_camera_layout() -> None:
    assert "cam0, cam3" in describe_camera_layout(("cam0", "cam3"), "separate")
    assert "tiled horizontally" in describe_camera_layout(
        ("cam0", "cam1", "cam2"), "horizontal_3"
    )
    assert "2x2 grid" in describe_camera_layout(
        ("cam0", "cam1", "cam2", "cam3"), "grid_2x2"
    )
