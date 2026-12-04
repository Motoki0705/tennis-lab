"""Build the shared B00 weather mesh and export its frozen camera-Z rasters."""

from __future__ import annotations

import argparse
import resource
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from adapter import (
    HIT,
    MANIFEST_SHA,
    PROXY_DEFINITION,
    PROXY_MISS_POLICY,
    SKY,
    UNKNOWN,
    _read_pin,
    _transform_points,
    camera_rays,
    scene_geometry,
)
from frozen_views import FrozenViews

from src.synthetic_data_generation.dataset.court.scale.publication import read_json
from src.utils.data.image_record_store import file_sha256
from src.utils.io import save_json_atomic
from src.utils.schema.court import (
    HALF_DOUBLES_WIDTH,
    HALF_LENGTH,
    NET_HEIGHT_CENTER,
    NET_HEIGHT_POST,
    NET_POST_OFFSET_X,
)

RAY_BATCH = 32_768
MAX_RSS_BYTES = 8 * 1024**3
TSDF_VOXEL_NHT = 0.005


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


def floor_component_height(local: np.ndarray, voxel_m: float) -> dict[str, Any]:
    """Find the first empty half-voxel bin above the height mode on court-000."""
    x, y, z = local.T
    samples = z[
        (abs(x) <= HALF_DOUBLES_WIDTH)
        & (abs(y) <= HALF_LENGTH)
        & (abs(y) > 2 * voxel_m)
    ]
    step = voxel_m / 2
    edges = np.arange(int(NET_HEIGHT_CENTER / step) + 1) * step
    counts, _ = np.histogram(samples, bins=edges)
    if not counts.any():
        raise ValueError("The pinned TSDF has no near-floor samples on court-000.")
    mode = int(np.argmax(counts))
    gaps = np.flatnonzero(counts[mode + 1 :] == 0)
    if not gaps.size:
        raise ValueError(
            "The pinned TSDF has no height gap above the court floor mode."
        )
    index = mode + 1 + int(gaps[0])
    return {
        "cutoff_m": float(edges[index]),
        "rule": "first_empty_half_voxel_bin_after_mode_below_net_center",
        "sample_roi": "court-000 doubles rectangle outside the two-voxel net slab",
        "sample_vertices": int(samples.size),
        "bin_edges_m": edges.tolist(),
        "bin_counts": counts.tolist(),
    }


def shared_mesh(
    vertices: np.ndarray, triangles: np.ndarray, geometry: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    box = geometry["vendor_scene"]
    forward = np.asarray(box["nht_from_court"]).reshape(4, 4)
    local = _transform_points(np.linalg.inv(forward), vertices)
    voxel_m = TSDF_VOXEL_NHT / geometry["nht_scene_units_per_metre"]
    floor = floor_component_height(local, voxel_m)
    above_floor = (local[:, 2][triangles] > floor["cutoff_m"]).all(axis=1)
    remaining = triangles[above_floor]
    # Stop one voxel before each post center so the net strip preserves the posts.
    x_limit = HALF_DOUBLES_WIDTH + NET_POST_OFFSET_X - voxel_m
    margin = 2 * voxel_m
    band_min = np.array([-x_limit, -margin, 0.0])
    band_max = np.array([x_limit, margin, NET_HEIGHT_POST + margin])
    net_flags: np.ndarray = np.zeros(len(remaining), dtype=bool)
    by_court = {}
    for court, transform in geometry["court_transforms"].items():
        matrix = np.asarray(transform).reshape(4, 4)
        points = _transform_points(np.linalg.inv(matrix), vertices)[remaining]
        intersects = (points.min(axis=1) <= band_max).all(axis=1) & (
            points.max(axis=1) >= band_min
        ).all(axis=1)
        by_court[court] = int(intersects.sum())
        net_flags |= intersects
    structure = remaining[~net_flags]
    used, inverse = np.unique(structure.ravel(), return_inverse=True)
    faces = inverse.reshape(-1, 3).astype(np.int32)
    lo_x, lo_y = box["minimum_m"][:2]
    hi_x, hi_y = box["maximum_m"][:2]
    corners = np.array(
        [[lo_x, lo_y, 0], [hi_x, lo_y, 0], [hi_x, hi_y, 0], [lo_x, hi_y, 0]]
    )
    floor_faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32) + len(used)
    result_vertices = np.concatenate(
        (vertices[used], _transform_points(forward, corners).astype(np.float32))
    )
    result_faces = np.concatenate((faces, floor_faces))
    return (
        result_vertices,
        result_faces,
        {
            "source_vertices": int(len(vertices)),
            "source_faces": int(len(triangles)),
            "tsdf_voxel_nht": TSDF_VOXEL_NHT,
            "tsdf_voxel_m": voxel_m,
            "floor_component": floor,
            "floor_removed_faces": int((~above_floor).sum()),
            "net_removed_faces": int(net_flags.sum()),
            "net_band": {
                "space": "local metres of each aligned court",
                "minimum_m": band_min.tolist(),
                "maximum_m": band_max.tolist(),
                "face_rule": "remove every intersecting triangle bounding box",
                "intersecting_faces_by_court_after_floor_filter": by_court,
            },
            "retained_structure_faces": int(len(structure)),
            "analytic_floor_faces": int(len(floor_faces)),
            "analytic_floor_xy_m": [[lo_x, lo_y], [hi_x, hi_y]],
            "vertices": int(len(result_vertices)),
            "faces": int(len(result_faces)),
            "bounds_min_nht": result_vertices.min(axis=0).tolist(),
            "bounds_max_nht": result_vertices.max(axis=0).tolist(),
        },
    )


def write_mesh(path: Path, vertices: np.ndarray, triangles: np.ndarray) -> None:
    ply = import_module("plyfile")
    xyz: np.ndarray = np.empty(
        len(vertices), dtype=[(axis, "<f4") for axis in ("x", "y", "z")]
    )
    for index, axis in enumerate(("x", "y", "z")):
        xyz[axis] = vertices[:, index]
    faces: np.ndarray = np.empty(
        len(triangles), dtype=[("vertex_indices", "<i4", (3,))]
    )
    faces["vertex_indices"] = triangles
    ply.PlyData(
        [
            ply.PlyElement.describe(xyz, "vertex"),
            ply.PlyElement.describe(faces, "face"),
        ],
        byte_order="<",
    ).write(str(path))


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
    depth: np.ndarray = np.full(height * width, np.inf, dtype=np.float32)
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
        z = result["tfar"] + near_z
        hit = (result["primID"] >= 0) & (z < far_z)
        depth[start:stop][hit] = z[hit]
    if not (depth > 0).all():
        raise ValueError("Static proxy contains invalid camera Z values.")
    return depth.reshape(height, width)


def classify(depth: np.ndarray, verified_sky: np.ndarray | None) -> np.ndarray:
    classes: np.ndarray = np.full(depth.shape, UNKNOWN, dtype=np.uint8)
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
    source_vertices, source_triangles = load_mesh(mesh_path, mesh_sha)
    vertices, triangles, mesh_stats = shared_mesh(
        source_vertices, source_triangles, scene_description
    )
    scene, mesh = mesh_intersector(vertices, triangles)
    output = output.resolve()
    if output.exists() or output.is_relative_to(views.root):
        raise ValueError("Use a new proxy output directory outside the frozen inputs.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".proxy-") as temporary:
        bundle = Path(temporary) / "proxy"
        bundle.mkdir()
        shared_path = bundle / "weather-proxy.ply"
        write_mesh(shared_path, vertices, triangles)
        shared_sha = file_sha256(shared_path)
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
                "definition": PROXY_DEFINITION,
                "miss_policy": PROXY_MISS_POLICY,
                "geometry": {"path": shared_path.name, "sha256": shared_sha},
                "mesh_sha256": shared_sha,
                "source_mesh_sha256": mesh_sha,
                "mesh": mesh_stats,
                "nht_scene_units_per_metre": scene_description[
                    "nht_scene_units_per_metre"
                ],
                "roles": roles,
                "near_z": scene_description["near_z"],
                "far_z": scene_description["far_z"],
                "peak_host_rss_bytes": peak_rss,
                "pixel_centres": "OpenCV centre-index K, equivalent to (u+0.5,v+0.5) with edge-coordinate K",
                "class_codes": {"hit": HIT, "sky": SKY, "unknown": UNKNOWN},
                "sky_masks_sha256": file_sha256(sky_masks_path)
                if sky_masks_path is not None
                else None,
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
