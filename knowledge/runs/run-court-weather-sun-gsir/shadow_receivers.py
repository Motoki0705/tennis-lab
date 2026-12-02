"""Freeze the ground footprint for all B00 directional shadow maps."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray
from prepare_scene import SUN_REFERENCE_COURT, load_alignment, load_views
from run_gsir import check_file, read_json, sha256, write_once

from src.utils.schema.court import (
    HALF_DOUBLES_WIDTH,
    HALF_LENGTH,
    NET_HEIGHT_POST,
    NET_POST_OFFSET_X,
    net_height_at_x,
)

Float64: TypeAlias = NDArray[np.float64]
SCHEMA = "tennis_s1_shadow_receivers_v1"
WEATHER_BOX_SOURCE = {
    "commit": "a9812893b62f79ddd0b1a4a938f7d876eb5f2609",
    "path": "knowledge/runs/run-court-weather-sun-weatheredit/adapter.py",
    "function": "scene_geometry",
}


def rectangle(low: Float64, high: Float64) -> Float64:
    return cast(
        Float64,
        np.array([[low[0], low[1]], [high[0], low[1]], [high[0], high[1]], [low[0], high[1]]]),
    )


def clip_polygon(vertices: Float64, affine: Float64) -> Float64:
    """Intersect a convex ground polygon with an affine half-plane."""
    if not len(vertices):
        return vertices
    signed = vertices @ affine[:2] + affine[2]
    kept = []
    for i, end in enumerate(vertices):
        a, b = signed[i - 1], signed[i]
        if (a < 0) != (b < 0):
            kept.append(vertices[i - 1] + (end - vertices[i - 1]) * (a / (a - b)))
        if b >= 0:
            kept.append(end)
    return cast(Float64, np.asarray(kept, dtype=np.float64).reshape(-1, 2))


def camera_ground(camera: dict[str, Any], nht_from_court: Float64, domain: Float64) -> Float64:
    """Clip finite ground against the full K frustum at its outer pixel edges."""
    rot = np.asarray(camera["R_w2c"], dtype=np.float64)
    ground_to_camera = rot @ nht_from_court[:3, [0, 1, 3]]
    ground_to_camera[:, 2] += camera["t_w2c"]
    u, v, z = np.asarray(camera["K"], dtype=np.float64) @ ground_to_camera
    clipped = domain
    for edge in (z - [0, 0, 0.01], u + z * 0.5, (camera["width"] - 0.5) * z - u,
                 v + z * 0.5, (camera["height"] - 0.5) * z - v):
        clipped = clip_polygon(clipped, edge)
    return clipped


def weather_box_m(corners_m: Float64, centers_m: Float64) -> Float64:
    """Apply WeatherEdit's apron and height rule to aligned court and camera points."""
    support = np.concatenate((corners_m, centers_m))
    low, high = support.min(axis=0), support.max(axis=0)
    low[:2] -= 3.0
    high[:2] += 3.0
    low[2] = min(0.0, float(corners_m[:, 2].min()))
    high[2] = max(8.0, float(high[2]) + 6.0)
    return cast(Float64, np.stack((low, high)))


def prepare(scene_root: Path, scene_sha: str) -> dict[str, Any]:
    scene_path = scene_root / "scene-manifest.json"
    check_file(scene_path, scene_sha)
    scene = read_json(scene_path, "court_weather_sun_scene_v1")
    camera_key = "cameras/calibration.json"
    points_key = "sparse/0/points3D.txt"
    for key in (camera_key, points_key):
        check_file(scene_root / key, scene["files"][key])
    cameras = read_json(scene_root / camera_key, "court_weather_sun_cameras_v1")
    location = scene["inputs"]["view_manifest"]
    views = load_views(Path(location["path"]), location["sha256"])
    if (
        cameras["view_manifest_sha256"] != location["sha256"]
        or cameras["split"] != "calibration"
        or len(cameras["cameras"]) != 32
        or [c["base_sample_id"] for c in cameras["cameras"]]
        != [v["base_sample_id"] for v in views["samples"]["calibration"]]
    ):
        raise ValueError("Shadow bounds require the frozen 32 calibration frusta")
    alignment = load_alignment(Path(scene["inputs"]["scene_root"]), views["scene"])
    court = alignment.layout.court(SUN_REFERENCE_COURT)
    nht_from_metric = alignment.metric_adapter.nht_matrix()
    nht_from_court = nht_from_metric @ court.scene_from_court.matrix()
    court_from_nht = np.linalg.inv(nht_from_court)
    plane_error = float(court.holdout_metrics["q95_error_m"])
    size = np.array([HALF_DOUBLES_WIDTH, HALF_LENGTH])
    play = rectangle(-size, size)
    play_xyz = np.column_stack((play, np.zeros(len(play))))
    all_court_corners = []
    for local_court in alignment.layout.courts:
        target = court_from_nht @ (nht_from_metric @ local_court.scene_from_court.matrix())
        all_court_corners.append(play_xyz @ target[:3, :3].T + target[:3, 3])
    corners = np.concatenate(all_court_corners)
    camera_centers = np.asarray([
        np.asarray(row["camera_to_nht_scene"]).reshape(4, 4)[:3, 3]
        for role in ("train", "calibration", "stress")
        for row in views["samples"][role]
    ])
    box = weather_box_m(corners, camera_centers @ court_from_nht[:3, :3].T + court_from_nht[:3, 3])
    court_ground = corners[:, :2]

    # All B00 frusta cross the horizon. Use the central 98% of the pinned ground
    # support per axis so an isolated SfM point cannot enlarge the shadow map.
    cloud = np.loadtxt(scene_root / points_key, usecols=(1, 2, 3))
    metric = cloud @ court_from_nht[:3, :3].T + court_from_nht[:3, 3]
    on_ground = metric[np.abs(metric[:, 2]) <= plane_error, :2]
    if len(on_ground) < 100:
        raise ValueError("The aligned ground lacks sparse point support")
    percentiles = np.percentile(on_ground, [1, 99], axis=0)
    finite_ground = np.vstack((percentiles, court_ground))
    domain = rectangle(finite_ground.min(0), finite_ground.max(0))
    frusta = [camera_ground(c, nht_from_court, domain) for c in cameras["cameras"]]
    ground = np.vstack((court_ground, *frusta))
    # Keep the geometric alignment uncertainty on each side of the ground plane.
    prism = np.vstack([np.column_stack((ground, np.full(len(ground), z))) for z in (-plane_error, plane_error)])
    receivers = prism @ nht_from_court[:3, :3].T + nht_from_court[:3, 3]
    net_x = [-HALF_DOUBLES_WIDTH / 2, 0.0, HALF_DOUBLES_WIDTH / 2]
    post_x = HALF_DOUBLES_WIDTH + NET_POST_OFFSET_X
    post_offsets = [-plane_error, 0.0, plane_error]
    return {
        "schema": SCHEMA,
        "scene_sha256": scene_sha,
        "view_manifest_sha256": location["sha256"],
        "calibration_cameras_sha256": scene["files"][camera_key],
        "sparse_ground_sha256": scene["files"][points_key],
        "alignment_sha256": views["scene"]["alignment"]["sha256"],
        "nht_from_reference_court": nht_from_court.tolist(),
        "weather_box": {
            "reference_court": SUN_REFERENCE_COURT,
            "minimum_m": box[0].tolist(),
            "maximum_m": box[1].tolist(),
            "source": WEATHER_BOX_SOURCE,
        },
        "receivers_nht": receivers.tolist(),
        "playable_half_extent_m": size.tolist(),
        "ground_clip_m": [domain.min(0).tolist(), domain.max(0).tolist()],
        "ground_seed_points": len(on_ground),
        "ground_alignment_q95_m": plane_error,
        "frustum_vertex_counts": [len(polygon) for polygon in frusta],
        "net": {
            "profile": [
                *[[x, net_height_at_x(x)] for x in net_x],
                *[[nominal + offset, NET_HEIGHT_POST]
                  for nominal in (-post_x, post_x) for offset in post_offsets],
            ],
            "post_probe_offsets_m": post_offsets,
            "post_x_m": post_x,
            "post_height_m": NET_HEIGHT_POST,
        },
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--scene-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = prepare(args.scene, args.scene_sha256)
    write_once(args.output, (json.dumps(plan, indent=2, allow_nan=False) + "\n").encode())
    print(sha256(args.output))


if __name__ == "__main__":
    main()
