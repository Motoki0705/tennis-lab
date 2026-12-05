from __future__ import annotations

import json
import os
import runpy
from pathlib import Path

import numpy as np
import pytest
from prepare_tsdf import block_bounds, capture_depth


def test_box_estimate_counts_inclusive_blocks_on_each_side_of_zero() -> None:
    corners = np.array([[-0.11, -0.01, 0.04], [0.07, 0.01, 0.05]])
    first, last, count, estimate = block_bounds(corners, 0.005)
    np.testing.assert_array_equal(first, [-2, -1, 0])
    np.testing.assert_array_equal(last, [1, 0, 0])
    assert count == 8
    assert estimate == pytest.approx(2 + 8 * 4096 * 96 / 2**30)


def test_camera_z_uses_frozen_colmap_rotation_and_translation(tmp_path: Path) -> None:
    images = tmp_path / "images.txt"
    images.write_text("1 0.7071067811865476 0 0.7071067811865476 0 0 0 1 1 a.png\n\n")
    count, depth = capture_depth(images, np.array([[-2.0, 0, 0.1], [1.0, 0, 0.3]]))
    assert count == 1
    assert depth == pytest.approx(3.0)


def test_fork_masks_depth_in_court_space_and_counts_shared_blocks(
    tmp_path: Path,
) -> None:
    if not (source := os.getenv("I2710_2DGS_SOURCE")):
        pytest.skip("Set I2710_2DGS_SOURCE to exercise the pinned vendor ROI code")
    roi = runpy.run_path(str(Path(source) / "utils/tsdf_region.py"))["TSDFRegion"]
    path = tmp_path / "plan.json"
    corners = np.array([[-0.025, -0.1, 0.04], [0.14, 0.2, 0.25]])
    low, high, count, _ = block_bounds(corners, 0.005)
    path.write_text(
        json.dumps(
            {
                "schema": "w2_b00_tsdf_plan_v1",
                "nht_from_court": np.eye(4).ravel().tolist(),
                "minimum_m": corners[0].tolist(),
                "maximum_m": corners[1].tolist(),
                "depth_trunc_scene": 0.35,
                "voxel_size_scene": 0.005,
                "sdf_trunc_scene": 0.02,
                "first_block": low.tolist(),
                "last_block": high.tolist(),
                "block_bound": count,
            }
        )
    )
    region = roi(path)
    transform = np.eye(4)
    transform[0, 3] = 0.01
    depth = np.array([[0.16, 0.16, 0.16], [np.nan, 0.12, 4.0]])
    result = region.mask_depth(depth, 1.0, 1.0, 1.0, 0.0, transform)
    np.testing.assert_array_equal(result, [[0, 0.16, 0], [0, 0.12, 0]])
    p = np.array([[-0.01, 0.0, 0.16], [-0.01, 0.0, 0.16]])
    region.add_world_points(p)
    assert region.block_count == 8
    with pytest.raises(ValueError, match="outside the registered box"):
        region.add_world_points(np.array([[1.0, 0, 0.16]]))
