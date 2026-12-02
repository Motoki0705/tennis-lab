"""Convert a pinned static triangle mesh to frozen B00 camera-Z proxy rasters."""

from __future__ import annotations

import argparse
import resource
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from adapter import MANIFEST_SHA, _read_pin, camera_rays, scene_geometry
from frozen_views import FrozenViews

from src.synthetic_data_generation.dataset.court.scale.publication import read_json
from src.utils.data.image_record_store import file_sha256
from src.utils.io import save_json_atomic

UNKNOWN, HIT, SKY = 0, 1, 2
RAY_BATCH = 32_768
MAX_RSS_BYTES = 8 * 1024**3


def load_mesh(path: Path, expected_sha: str) -> tuple[np.ndarray, np.ndarray]:
    if file_sha256(path) != expected_sha:
        raise ValueError("The static mesh hash differs from its W2 receipt.")
    ply = import_module("plyfile").PlyData.read(
        str(path), mmap="r", known_list_len={"face": {"vertex_indices": 3}}
    )
    vertex_data = ply["vertex"].data
    # PLY may store extra vertex attributes. Raycast the positions directly.
    xyz = np.column_stack([vertex_data[name] for name in ("x", "y", "z")]).astype(
        np.float32
    )
    faces = ply["face"].data["vertex_indices"]
    triangles = np.stack(faces) if faces.dtype == object and len(faces) else faces
    if (
        len(xyz) < 3
        or not np.isfinite(xyz).all()
        or triangles.ndim != 2
        or triangles.shape[1] != 3
        or len(triangles) == 0
        or not np.issubdtype(triangles.dtype, np.integer)
        or triangles.min() < 0
        or triangles.max() >= len(xyz)
        or triangles.max() > np.iinfo(np.int32).max
    ):
        raise ValueError(
            "Expected a nonempty finite triangle mesh with valid face indices."
        )
    return np.ascontiguousarray(xyz), np.ascontiguousarray(triangles, dtype=np.int32)


def mesh_intersector(vertices: np.ndarray, triangles: np.ndarray) -> tuple[Any, Any]:
    scene = import_module("embreex.rtcore_scene").EmbreeScene()
    mesh = import_module("embreex.mesh_construction").TriangleMesh(
        scene, vertices, triangles
    )
    return scene, mesh


def raycast_camera_z(
    scene: Any,
    width: int,
    height: int,
    intrinsics: np.ndarray,
    camera_to_nht_scene: np.ndarray,
    near_z: float,
    far_z: float,
) -> np.ndarray:
    """Use rays with camera z=1, so the unnormalized ray parameter is camera Z."""
    # In edge coordinates the centers are (u+0.5, v+0.5) and so is K's shift.
    # Frozen OpenCV K is already in centre-index coordinates.
    rays = camera_rays(width, height, intrinsics).reshape(-1, 3)
    depth = np.full(height * width, np.inf, dtype=np.float32)
    rotation = camera_to_nht_scene[:3, :3]
    center = camera_to_nht_scene[:3, 3]
    for start in range(0, len(rays), RAY_BATCH):
        stop = min(start + RAY_BATCH, len(rays))
        direction = np.ascontiguousarray(
            rays[start:stop] @ rotation.T, dtype=np.float32
        )
        origin = np.ascontiguousarray(center + near_z * direction, dtype=np.float32)
        result = scene.run(
            origin,
            direction,
            dists=np.full(stop - start, far_z - near_z, dtype=np.float32),
            output=1,
        )
        hit = result["primID"] >= 0
        depth[start:stop][hit] = result["tfar"][hit] + near_z
    if not (depth > 0).all():
        raise ValueError("Static proxy contains invalid camera Z values.")
    return depth.reshape(height, width)


def classify(depth: np.ndarray, verified_sky: np.ndarray | None) -> np.ndarray:
    classes = np.full(depth.shape, UNKNOWN, dtype=np.uint8)
    hit = np.isfinite(depth)
    classes[hit] = HIT
    if verified_sky is not None:
        if verified_sky.dtype != bool or verified_sky.shape != depth.shape:
            raise ValueError("Verified sky needs a same-raster boolean mask.")
        if (verified_sky & hit).any():
            raise ValueError("The verified sky mask overlaps hits on the static mesh.")
        classes[verified_sky] = SKY
    return classes


def export_proxy(
    views: FrozenViews,
    scene_root: Path,
    mesh_path: Path,
    mesh_sha: str,
    roles: list[str],
    output: Path,
    sky_masks_path: Path | None,
) -> Path:
    scene_description = scene_geometry(views, scene_root)
    rows = [row for role in roles for row in views.rows(role)]
    ids = {r["base_sample_id"] for r in rows}
    if not rows or len(ids) != len(rows):
        raise ValueError("The requested frozen roles must contain unique view IDs.")
    sky_pins: dict[str, Any] = {}
    if sky_masks_path is not None:
        masks = read_json(sky_masks_path)
        if (masks.get("schema"), masks.get("view_manifest_sha256")) != (
            "court_weather_sun_reviewed_sky_v1",
            views.sha,
        ):
            raise ValueError("Expected reviewed sky masks for the same frozen views.")
        sky_pins = masks["views"]
        if not sky_pins.keys() <= ids:
            raise ValueError(
                "Sky masks contain IDs outside the requested frozen roles."
            )
    scene, mesh = mesh_intersector(*load_mesh(mesh_path, mesh_sha))
    output = output.resolve()
    if output.exists() or output.is_relative_to(views.root):
        raise ValueError("Use a new proxy output directory outside the frozen inputs.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".proxy-") as temporary:
        bundle = Path(temporary) / "proxy"
        bundle.mkdir()
        records = {}
        for row in rows:
            key = row["base_sample_id"]
            camera = row["camera"]
            depth = raycast_camera_z(
                scene,
                camera["width"],
                camera["height"],
                np.asarray(camera["intrinsics"]).reshape(3, 3),
                np.asarray(row["camera_to_nht_scene"]).reshape(4, 4),
                scene_description["near_z"],
                scene_description["far_z"],
            )
            sky = None
            if sky_masks_path is not None and key in sky_pins:
                sky = np.load(
                    _read_pin(sky_pins[key], sky_masks_path.parent), allow_pickle=False
                )
            classes = classify(depth, sky)
            z_path, class_path = (
                bundle / (key + ".npy"),
                bundle / (key + ".classes.npy"),
            )
            np.save(z_path, depth, allow_pickle=False)
            np.save(class_path, classes, allow_pickle=False)
            counts = np.bincount(classes.ravel(), minlength=3)
            records[key] = {
                "path": z_path.name,
                "sha256": file_sha256(z_path),
                "classes": {"path": class_path.name, "sha256": file_sha256(class_path)},
                "pixels": {
                    "hit": int(counts[HIT]),
                    "sky": int(counts[SKY]),
                    "unknown": int(counts[UNKNOWN]),
                },
                "coverage": float(counts[HIT] / depth.size),
            }
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        if peak_rss > MAX_RSS_BYTES:
            raise ValueError("CPU mesh conversion exceeded the 8 GiB host RSS budget.")
        # Keep the mesh wrapper alive through every Embree query.
        del mesh
        save_json_atomic(
            {
                "schema": "court_weather_sun_proxy_v1",
                "kind": "verified_static_geometry",
                "depth_space": "nht_camera_z",
                "view_manifest_sha256": views.sha,
                "mesh_sha256": mesh_sha,
                "roles": roles,
                "near_z": scene_description["near_z"],
                "far_z": scene_description["far_z"],
                "peak_host_rss_bytes": peak_rss,
                "pixel_centres": "OpenCV centre-index K, equivalent to (u+0.5,v+0.5) with edge-coordinate K",
                "class_codes": {"hit": HIT, "sky": SKY, "unknown": UNKNOWN},
                "sky_masks_sha256": file_sha256(sky_masks_path)
                if sky_masks_path is not None
                else None,
                "net_mesh_review": "Verify open net holes on registered views before accepting net occlusion.",
                "views": records,
            },
            bundle / "proxy-manifest.json",
        )
        bundle.rename(output)
    return output / "proxy-manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "scene-root", "mesh", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--mesh-sha256", required=True)
    parser.add_argument(
        "--role", action="append", choices=("calibration", "train", "stress", "fit_val")
    )
    parser.add_argument("--reviewed-sky-masks", type=Path)
    args = parser.parse_args()
    views = FrozenViews.read(args.inputs, MANIFEST_SHA)
    print(
        export_proxy(
            views,
            args.scene_root,
            args.mesh,
            args.mesh_sha256,
            args.role or ["calibration"],
            args.output,
            args.reviewed_sky_masks,
        )
    )


if __name__ == "__main__":
    main()
