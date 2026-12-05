"""Pin the shared B00 weather box and the bounded 2DGS TSDF recipe."""

from __future__ import annotations

import argparse
import math
from itertools import product
from pathlib import Path

import numpy as np
from adapter import scene_geometry
from frozen_views import FrozenViews
from prepare_inputs import VIEW_SHA, read_pin
from scipy.spatial.transform import Rotation

from src.utils.io import save_json_atomic

CAPTURE_SHA = "53107dda7119fcd61c66831f5bbc730e7199243a8bc71a92c29b0df8042676cd"
PLY_SHA = "6c313d0ce19f198a455ac5d4fb8b5360c7866635445f340397d133d2a14abce0"
SDF_TRUNC = 0.02
BLOCK_EDGE = 16


def block_bounds(
    corners: np.ndarray, voxel_size: float
) -> tuple[np.ndarray, np.ndarray, int, float]:
    edge = BLOCK_EDGE * voxel_size
    first = np.floor((corners.min(axis=0) - SDF_TRUNC) / edge).astype(np.int64)
    last = np.floor((corners.max(axis=0) + SDF_TRUNC) / edge).astype(np.int64)
    count = int(np.prod(last - first + 1))
    estimate = 2.0 + (2 * 48 * BLOCK_EDGE**3 * count) / 2**30
    return first, last, count, estimate


def capture_depth(images: Path, corners: np.ndarray) -> tuple[int, float]:
    lines = iter(images.read_text().splitlines())
    poses = []
    for line in lines:
        if not line or line.startswith("#"):
            continue
        fields = line.split(maxsplit=9)
        if len(fields) != 10 or next(lines).startswith("#"):
            raise ValueError("Expected two-line COLMAP image records")
        poses.append([float(value) for value in fields[1:8]])
    data = np.asarray(poses, dtype=np.float64)
    if not poses or not np.isfinite(data).all():
        raise ValueError("Missing or nonfinite captured camera poses")
    rotation = Rotation.from_quat(data[:, [1, 2, 3, 0]]).as_matrix()
    depth = rotation[:, 2] @ corners.T + data[:, 6, None]
    return len(poses), float(depth.max())


def prepare(
    views: FrozenViews, scene: Path, captures: Path, ply: Path, output: Path
) -> None:
    geometry = scene_geometry(views, scene)
    box = geometry["vendor_scene"]
    scale = geometry["nht_scene_units_per_metre"]
    basis = np.asarray(box["nht_from_court"]).reshape(4, 4)
    low, high = box["minimum_m"], box["maximum_m"]
    corners = np.asarray(list(product(*zip(low, high, strict=True))))
    world = corners @ basis[:3, :3].T + basis[:3, 3]
    count, z_max = capture_depth(read_pin(captures, CAPTURE_SHA), world)
    if count != 429 or z_max <= 0:
        raise ValueError("Expected 429 pinned B00 captures and positive depth")
    read_pin(ply, PLY_SHA)
    _, _, _, fine_estimate = block_bounds(world, 0.004)
    voxel = 0.004 if fine_estimate <= 7 else 0.005
    first, last, blocks, estimate = block_bounds(world, voxel)
    depth_metres = math.ceil(z_max / scale * 10) / 10
    record = {
        "schema": "w2_b00_tsdf_plan_v1",
        "view_manifest_sha256": views.sha,
        "capture_images_sha256": CAPTURE_SHA,
        "static_ply_sha256": PLY_SHA,
        "capture_count": count,
        "minimum_m": low,
        "maximum_m": high,
        "nht_from_court": box["nht_from_court"],
        "nht_scene_units_per_metre": scale,
        "max_camera_z_scene": z_max,
        "depth_trunc_m": depth_metres,
        "depth_trunc_scene": depth_metres * scale,
        "voxel_size_scene": voxel,
        "sdf_trunc_scene": SDF_TRUNC,
        "first_block": first.tolist(),
        "last_block": last.tolist(),
        "block_bound": blocks,
        "dense_estimate_rss_gib": estimate,
        "dense_estimate_rss_gib_at_0_004": fine_estimate,
    }
    save_json_atomic(record, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("views", "scene", "captures", "ply", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    prepare(
        FrozenViews.read(args.views, VIEW_SHA),
        args.scene,
        args.captures,
        args.ply,
        args.output,
    )


if __name__ == "__main__":
    main()
