"""Raycast a fixed TSDF proxy at camera pixel centers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def rays_in_world(
    K: np.ndarray,
    pose: np.ndarray,
    width: int,
    height: int,
    near: float,
) -> np.ndarray:
    u, v = np.meshgrid(
        np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64)
    )
    pixels = np.stack((u, v, np.ones_like(u)), axis=-1)
    directions = pixels @ np.linalg.inv(K).T @ pose[:3, :3].T
    # Leave camera-ray z equal to one. Raycaster t then measures camera z.
    origins = pose[:3, 3] + near * directions
    return np.concatenate((origins, directions), axis=-1).astype(np.float32)


def cast_proxy(mesh_path: Path, views: list[dict], output: Path) -> None:
    import open3d as o3d

    mesh = o3d.t.io.read_triangle_mesh(str(mesh_path))
    if mesh.is_empty() or len(mesh.triangle.indices) == 0:
        raise ValueError(f"Expected a nonempty fixed triangle mesh at {mesh_path}")
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(mesh)
    output.mkdir(parents=True, exist_ok=False)
    for view in views:
        K = np.asarray(view["K"], dtype=np.float64).reshape(3, 3)
        pose = np.asarray(view["camera_to_nht_scene"], dtype=np.float64).reshape(4, 4)
        near = float(view["near"])
        rays = rays_in_world(K, pose, view["width"], view["height"], near)
        z = scene.cast_rays(o3d.core.Tensor(rays), nthreads=2)["t_hit"].numpy() + near
        if np.isnan(z).any() or np.any(z <= 0):
            raise ValueError(f"Invalid proxy hits for {view['id']}")
        z[z >= view["far"]] = np.inf
        np.save(output / f"{view['id']}.npy", z, allow_pickle=False)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mesh", type=Path, required=True)
    p.add_argument("--views", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    cast_proxy(a.mesh, json.loads(a.views.read_text())["views"], a.output)


if __name__ == "__main__":
    main()
