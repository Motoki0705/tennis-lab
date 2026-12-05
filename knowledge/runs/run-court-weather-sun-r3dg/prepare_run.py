"""Validate the read-only B00 receipts and make a headless S2 request."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
from lighting import SKY_SCALE, SUN_DIAMETER_DEG, direct_radiance, sun_disk_samples

from src.synthetic_data_generation.dataset.court.scale.publication import contained
from src.utils.data.image_record_store import file_sha256
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import save_json_atomic

Json = dict[str, Any]
VIEW_SHA = "a253af5aff4927cc5dabdca095149e8bf7662e4d3136222637333ac89504494b"
SCENE_SHA = "a81e98d6c2284fea3ef1e8e720a2f521f1f6bf12c2389a3f27de26745bee8816"
LIGHT_SHA = "b32df9b9cc5e6511bea9a44f649d5e3d56880f884ce92cb18c4be6b21806f96d"
S1_RECEIVER_SHA = "117252dc185a91c4264e47c96b7e903b86aa93d951f0e8b73658e72c09f294ea"
# Keep the public tracer's 0.9 transmittance cutoff. Distances are in physical metres.
RAY_BIAS_M = 0.005
RAY_NEAR_M = 0.005


def pinned_path(root: Path, files: Json, relative: str) -> Path:
    path: Path = contained(root, relative)
    if file_sha256(path) != files[relative]:
        raise ValueError(f"SHA-256 mismatch for {relative}")
    return path


def pinned_document(root: Path, files: Json, relative: str) -> Json:
    document = read_pinned_json(contained(root, relative), files[relative])
    if not isinstance(document, dict):
        raise ValueError(f"Expected a JSON mapping in {relative}")
    return document


def production_receivers(path: Path, scene: Json) -> Json:
    plan = read_pinned_json(path, S1_RECEIVER_SHA)
    if (
        plan["schema"] != "tennis_s1_shadow_receivers_v1"
        or plan["scene_sha256"] != SCENE_SHA
        or plan["view_manifest_sha256"] != VIEW_SHA
        or plan["calibration_cameras_sha256"]
        != scene["files"]["cameras/calibration.json"]
        or plan["weather_box"]["reference_court"] != "court-000"
    ):
        raise ValueError(
            "Direct sunlight must use the S1 receiver plan for these inputs"
        )
    keys = (
        "weather_box",
        "nht_from_reference_court",
        "playable_half_extent_m",
        "ground_alignment_q95_m",
        "net",
    )
    return {key: plan[key] for key in keys}


def shadow_comparison_ids(rows: list[Json]) -> list[str]:
    previous = [rows[i * (len(rows) - 1) // 3] for i in range(4)]
    angles = {(a, e) for a in (0, 90, 180, 270) for e in (45, 75)}
    chosen: dict[tuple[int, int], str] = {}
    for row in (*previous, *rows):
        angle = row["light"]["azimuth_deg"], row["light"]["elevation_deg"]
        if angle in angles:
            chosen.setdefault(angle, row["camera"]["base_sample_id"])
    if chosen.keys() != angles:
        raise ValueError("The S1 direct-sun comparison requires all eight angle pairs")
    ids = set(chosen.values())
    return [
        row["camera"]["base_sample_id"]
        for row in rows
        if row["camera"]["base_sample_id"] in ids
    ]


def b00_request(
    scene_root: Path,
    lighting_root: Path,
    views_path: Path,
    profile: str,
    receivers: Path | None = None,
) -> Json:
    if (profile == "production") != (receivers is not None):
        raise ValueError("Production requires the pinned S1 receiver plan")
    views = read_pinned_json(views_path, VIEW_SHA)
    scene = read_pinned_json(scene_root / "scene-manifest.json", SCENE_SHA)
    lighting = read_pinned_json(lighting_root / "lighting-manifest.json", LIGHT_SHA)
    if (
        views["schema"] != "court_weather_sun_view_manifest_v1"
        or scene["schema"] != "court_weather_sun_scene_v1"
        or lighting["schema"] != "court_weather_sun_lighting_v1"
        or scene["inputs"]["view_manifest"]["sha256"] != VIEW_SHA
        or lighting["view_manifest"]["sha256"] != VIEW_SHA
    ):
        raise ValueError(
            "The scene and lighting must derive from the same frozen views"
        )
    files = scene["files"]
    for filename in ("cameras.txt", "images.txt", "points3D.ply"):
        pinned_path(scene_root, files, f"sparse/0/{filename}")
    captures = pinned_document(scene_root, files, "captured-splits.json")["images"]
    train = [r for r in captures if r["split"] == "train"]
    split_counts = {"train": len(train), "validation": len(captures) - len(train)}
    if split_counts != {"train": 429, "validation": 62}:
        raise ValueError(f"Unexpected B00 split: {split_counts}")
    if profile == "smoke":
        # Spread the four captures across the fixed acquisition order.
        train = [train[i * (len(train) - 1) // 3] for i in range(4)]
    for capture in train:
        pinned_path(scene_root, files, f"images/{capture['image']}")
    cameras = pinned_document(scene_root, files, "cameras/calibration.json")
    frozen_ids = [r["base_sample_id"] for r in views["samples"]["calibration"]]
    assignments = lighting["assignments"]["calibration"]
    if (
        len(frozen_ids) != 32
        or len(set(frozen_ids)) != 32
        or [r["base_sample_id"] for r in cameras["cameras"]] != frozen_ids
        or [a["base_sample_id"] for a in assignments] != frozen_ids
    ):
        raise ValueError(
            "Camera or lighting order differs from the 32 frozen calibration IDs"
        )
    rows: Iterator[tuple[Json, Json]] = zip(
        cameras["cameras"], assignments, strict=True
    )
    if profile == "smoke":
        rows = islice(rows, 4)
    render = []
    lights: dict[str, Json] = {}
    for camera, assignment in rows:
        light_id = assignment["light_id"]
        if light_id not in lights:
            lights[light_id] = pinned_document(
                lighting_root, lighting["files"], f"lights/{light_id}.json"
            )
        render.append(
            {"camera": camera, "light_id": light_id, "light": lights[light_id]}
        )
    request = {
        "schema": "r3dg_tennis_b00_v1",
        "profile": profile,
        "scene_root": str(scene_root.resolve()),
        "scene_sha256": SCENE_SHA,
        "lighting_sha256": LIGHT_SHA,
        "view_sha256": VIEW_SHA,
        "train_ids": [r["camera_id"] for r in train],
        "units_per_metre": scene["nht_scene_units_per_metre"],
        "ray_bias_m": RAY_BIAS_M,
        "ray_near_m": RAY_NEAR_M,
        "render": render,
    }
    if receivers is not None:
        request.update(
            receiver_plan=production_receivers(receivers, scene),
            receiver_plan_sha256=S1_RECEIVER_SHA,
            direct_sun_ids=shadow_comparison_ids(render),
        )
    return request


def fixture_request() -> Json:
    recipes = []
    for sign in (1, -1):
        center = np.array([sign, 0, 1]) / np.sqrt(2)
        directions, weights = sun_disk_samples(center, 8)
        recipes.append(
            {
                "direction_to_sun_in_nht_scene": center.tolist(),
                "sun_disk_diameter_deg": SUN_DIAMETER_DEG,
                "sun_radiance": direct_radiance(1.0),
                "sky": {"axis_in_nht_scene": [0, 0, 1], "scale": SKY_SCALE},
                "linear_color": {"sun_and_sky_rgb": [1, 1, 1]},
                "disk_samples": {
                    "directions_in_nht_scene": directions[[0, 4]].tolist(),
                    "weights_sr": [float(weights.sum()) / 2] * 2,
                },
            }
        )
    return {
        "schema": "r3dg_tennis_fixture_v1",
        "units_per_metre": 1.0,
        "ray_bias_m": RAY_BIAS_M,
        "ray_near_m": RAY_NEAR_M,
        "expected_shadow_m": 1.0,
        "fixtures": recipes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    cmds = parser.add_subparsers(dest="command", required=True)
    cmds.add_parser("fixture")
    b00 = cmds.add_parser("b00")
    b00.add_argument("--scene", type=Path, required=True)
    b00.add_argument("--lighting", type=Path, required=True)
    b00.add_argument("--views", type=Path, required=True)
    b00.add_argument(
        "--profile", choices=("smoke", "full", "production"), required=True
    )
    b00.add_argument("--receivers", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Request output already exists")
    if args.command == "fixture":
        payload = fixture_request()
    else:
        output = args.output.resolve()
        if any(
            output.is_relative_to(path.resolve())
            for path in (args.scene, args.lighting, args.views.parent)
        ):
            parser.error("Request output is inside a frozen input directory")
        payload = b00_request(
            args.scene, args.lighting, args.views, args.profile, args.receivers
        )
    save_json_atomic(payload, args.output, indent=2)
    print(f"{file_sha256(args.output)}  {args.output}")


if __name__ == "__main__":
    main()
