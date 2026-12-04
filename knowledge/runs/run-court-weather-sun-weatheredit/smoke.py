"""Run the bounded W1 synthetic and B00 calibration probes in training queue."""

from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path
from time import monotonic
from typing import Any

import numpy as np
from adapter import (
    MANIFEST_SHA,
    camera_rays,
    compose_jpeg,
    court_plane_depth,
    read_proxy_depth,
    read_shared_proxy,
    render_layers,
    scene_geometry,
    vendor_view,
    verified_weatheredit_build,
)
from calibration_metrics import DISTANCE_BINS_M as DISTANCE_BINS_M
from calibration_metrics import measure_attenuation as _measure_attenuation
from calibration_metrics import measure_weather
from composite import srgb_to_linear
from frozen_views import IMAGE_SIZE, FrozenViews
from geometry_qa import GEOMETRY_RULE, MAX_MISSING_FRACTION
from qa_anchors import FitSettings
from qa_metrics import (
    LUMINANCE,
    _read_masks,
    geometry_summary,
    linear_rgb,
    measure_color,
    measure_points,
)

from src.synthetic_data_generation.dataset.court.scale.publication import read_json
from src.utils.data.image_record_store import file_sha256
from src.utils.io import save_json_atomic

QA_ANCHORS_SHA = "b16ac69a66db63d2f4bcddfa5e180edfb5d6585263e3a56468bb8644a66e8984"
CANDIDATES = {
    "rain": {
        "rain-reduced": {"count": 10_000, "scale_factor": 0.8, "opacity_factor": 0.75},
        "rain-upstream": {"count": 30_000, "scale_factor": 1.0, "opacity_factor": 1.0},
    },
    "fog": {
        "fog-reduced": {"count": 150_000, "scale_factor": 0.85, "opacity_factor": 0.8},
        "fog-upstream": {"count": 700_000, "scale_factor": 1.0, "opacity_factor": 1.0},
    },
}
LADDER = {
    effect: {
        f"{effect}-step-{index}": {
            "count": count,
            "scale_factor": 1.0,
            "opacity_factor": exponent,
            "opacity_rule": "optical_depth",
        }
        for index, (count, exponent) in enumerate(steps, 1)
    }
    for effect, steps in {
        "rain": [
            (10000, 0.7),
            (20000, 0.85),
            (30000, 1.0),
            (45000, 1.1),
            (60000, 1.25),
        ],
        "fog": [
            (2000, 0.75),
            (4000, 0.8),
            (8000, 0.85),
            (15000, 0.9),
            (25000, 1.0),
            (50000, 1.0),
            (100000, 1.0),
        ],
    }.items()
}
GRID_PROXY_SHA = "f7a3cc06128768fbb5dadf5e50b0f7eaae279c79c9a7f59b871a97ef3c3935b8"
GRID = {
    effect: {
        f"{effect}-g{index}": {
            "count": count,
            "scale_factor": 1.0,
            "opacity_factor": exponent,
            "opacity_rule": "optical_depth",
        }
        for index, (count, exponent) in enumerate(steps, 1)
    }
    for effect, steps in {
        "rain": [
            (10_000, 0.7),
            (20_000, 0.85),
            (30_000, 1.0),
            (45_000, 1.1),
            (60_000, 1.25),
            (90_000, 1.45),
        ],
        "fog": [
            (1_000, 0.7),
            (2_000, 0.75),
            (6_000, 0.83),
            (15_000, 0.9),
            (25_000, 1.0),
            (100_000, 1.0),
        ],
    }.items()
}


def grid_geometry_gate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    geometry = geometry_summary(
        [point for row in rows for point in row["geometry_points"]]
    )
    complete = len(rows) == len({row["base_sample_id"] for row in rows}) == 32
    finite = all(
        row["color"]["raster_quality"]["whole_frame"]["vendor"]["nonfinite_pixels"] == 0
        for row in rows
    )
    p95, missing = geometry["p95_px512"], geometry["vendor_missing_fraction"]
    return {
        "geometry": geometry,
        "checks": {
            "complete_finite_inventory": complete and finite,
            "displacement_p95": p95 is not None and p95 <= 2.0,
            "vendor_missing": missing is not None and missing <= MAX_MISSING_FRACTION,
        },
        "passed": (
            complete
            and finite
            and p95 is not None
            and p95 <= 2.0
            and missing is not None
            and missing <= MAX_MISSING_FRACTION
        ),
    }


def run_fixture(vendor: Path, work: Path) -> dict[str, Any]:
    started = monotonic()
    inputs = work / "inputs"
    inputs.mkdir(parents=True)
    width, height = 160, 96
    near_z, far_z = 0.1, 4.0
    k = np.array([[121, 5, 73], [-3, 112, 45], [0, 0, 1]], dtype=float)
    floor, open_view = inputs / "floor.npy", inputs / "open.npy"
    np.save(floor, np.full((height, width), 2, dtype=np.float32))
    np.save(open_view, np.full((height, width), np.inf, dtype=np.float32))
    state = inputs / "known.npz"
    points = np.array([[-0.17, 0.03, 1.5], [0.37, 0.08, 3], [0, 0, 4.5], [0, 0, 0.08]])
    np.savez(
        state,
        position=points,
        scale=np.full((4, 3), 0.025),
        quaternion_wxyz=np.tile([1, 0, 0, 0], (4, 1)),
        opacity=np.full(4, 0.8),
        linear_rgb=np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 0]]),
    )
    scene = {
        "minimum_m": [-0.8, -0.3, 0.3],
        "maximum_m": [0.8, 0.3, 3.6],
        "nht_from_court": np.eye(4).ravel().tolist(),
        "source_unit_m": 0.22,
    }
    rows, known = [], []
    for index, x in enumerate((-0.32, -0.09, 0.14, 0.32)):
        pose = np.eye(4)
        pose[0, 3], pose[1, 3] = x, 0.05 * (index % 2)
        fields = {
            "width": width,
            "height": height,
            "K": k.ravel().tolist(),
            "camera_to_scene": pose.ravel().tolist(),
            "near_z": near_z,
            "far_z": far_z,
            "proxy_z": str(floor),
        }
        key = f"known-{index}"
        rows.append({**fields, "id": key, "known_gaussians": str(state)})
        front = k @ (points[0] - pose[:3, 3])
        known.append({"id": key, "expected_xy": (front[:2] / front[2]).tolist()})
        for effect, count in (("rain", 3_000), ("fog", 5_000)):
            rows.append(
                {
                    **fields,
                    "id": f"{effect}-{index}",
                    "weather": {
                        "kind": effect,
                        "strength": "weak",
                        "particle_seed": 42,
                        "time_tick": 11,
                    },
                    "recipe": {
                        "count": count,
                        "scale_factor": 1.0,
                        "opacity_factor": 1.0,
                    },
                }
            )
    rows.append({**rows[0], "id": "known-open", "proxy_z": str(open_view)})
    report = render_layers(vendor, work / "render", scene, rows)
    v, u = np.indices((height, width))
    for item in known:
        with np.load(work / "render/layers" / (item["id"] + ".npz")) as layer:
            rgb, t = layer["premultiplied_linear_rgb"], layer["transmittance"]
        red = rgb[..., 0]
        if (
            red.sum() <= 0
            or np.any(rgb[..., 1:] != 0)
            or np.any(t < 0)
            or np.all(t == 1)
        ):
            raise ValueError(
                f"Known front/back weather occlusion failed in {item['id']}."
            )
        actual = np.array([(red * u).sum(), (red * v).sum()]) / red.sum()
        error = float(np.linalg.norm(actual - item["expected_xy"]))
        if error > 0.6 or not np.allclose(red, 1 - t, atol=2e-6):
            raise ValueError(
                f"Known projection or transmission error in {item['id']}: {error} px."
            )
        item.update(measured_xy=actual.tolist(), error_px=error)
    with np.load(work / "render/layers/known-open.npz") as layer:
        if not (layer["premultiplied_linear_rgb"][..., 2] > 0).any():
            raise ValueError("Rear particle failed the open-ray control.")
    for effect in ("rain", "fog"):
        same_episode = [r for r in report["views"] if r["id"].startswith(effect + "-")]
        if len({r["sampled_state_sha256"] for r in same_episode}) != 1:
            raise ValueError(f"{effect} state changed with camera order.")
        for row in same_episode:
            with np.load(work / "render/layers" / row["file"]) as layer:
                if not (layer["transmittance"] < 1).any():
                    raise ValueError(f"No fixture {effect} rendered in {row['id']}.")
    result = {
        "geometry": known,
        "render": report,
        "wall_seconds": monotonic() - started,
    }
    save_json_atomic(result, work / "fixture.json")
    return result


def select_calibration(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = []
    counts: Counter[tuple[str, str]] = Counter()
    for row in rows:
        weather = row["edit"]["weather"]
        key = (weather["kind"], weather["strength"])
        if counts[key] < 4:
            selected.append(row)
            counts[key] += 1
    if counts != {
        (effect, level): 4 for effect in ("rain", "fog") for level in ("weak", "medium")
    }:
        raise ValueError(
            "Expected four frozen views for every candidate effect and strength."
        )
    return selected


def diagnostic_floor_z(
    rays: np.ndarray, pose: np.ndarray, scene: dict[str, Any]
) -> np.ndarray:
    depth: np.ndarray = np.full(rays.shape[:2], np.inf, dtype=np.float32)
    for transform in scene["court_transforms"].values():
        local = np.asarray(transform).reshape(4, 4)
        hit = court_plane_depth(rays, pose, local, scene["near_z"], scene["far_z"])
        np.minimum(depth, hit, out=depth)
    return depth


def prepare_geometry_proxy(
    row: dict[str, Any], scene: dict[str, Any], destination: Path
) -> np.ndarray:
    k = np.asarray(row["camera"]["intrinsics"]).reshape(3, 3)
    pose = np.asarray(row["camera_to_nht_scene"]).reshape(4, 4)
    width, height = IMAGE_SIZE
    rays = camera_rays(width, height, k)
    depth = diagnostic_floor_z(rays, pose, scene)
    np.save(destination, depth, allow_pickle=False)
    distance: np.ndarray = (
        depth * np.linalg.norm(rays, axis=2) / scene["nht_scene_units_per_metre"]
    ).astype(np.float32)
    return distance


def run_calibration(
    views: FrozenViews,
    scene: dict[str, Any],
    anchor_root: Path,
    vendor: Path,
    work: Path,
    *,
    candidates: dict[str, Any] = CANDIDATES,
    dense_probe: bool = True,
    grid_proxy: Path | None = None,
) -> dict[str, Any]:
    started = monotonic()
    anchors_path = anchor_root / "qa-anchors.json"
    if file_sha256(anchors_path) != QA_ANCHORS_SHA:
        raise ValueError("Frozen QA anchor bundle changed.")
    anchor_doc = read_json(anchors_path)
    fit_settings = FitSettings(**anchor_doc["fit_settings"])
    frozen_anchors = {row["base_sample_id"]: row for row in anchor_doc["views"]}
    inputs = work / "proxy"
    inputs.mkdir(parents=True)
    images = work / "images"
    images.mkdir()
    full_calibration = views.calibration()
    ordinals = {
        row["base_sample_id"]: index for index, row in enumerate(full_calibration, 1)
    }
    rows = (
        full_calibration
        if grid_proxy is not None
        else select_calibration(full_calibration)
    )
    by_id = {r["base_sample_id"]: r for r in rows}
    proxy_paths = {}
    distances = {}
    if grid_proxy is not None:
        if file_sha256(grid_proxy) != GRID_PROXY_SHA:
            raise ValueError("The W1/W2 calibration proxy hash changed.")
        proxy = read_shared_proxy(grid_proxy, views, scene)
        for key, row in by_id.items():
            proxy_paths[key], depth = read_proxy_depth(
                grid_proxy, proxy, key, IMAGE_SIZE
            )
            rays = camera_rays(
                row["camera"]["width"],
                row["camera"]["height"],
                np.asarray(row["camera"]["intrinsics"]).reshape(3, 3),
            )
            distances[key] = (
                depth
                * np.linalg.norm(rays, axis=2)
                / scene["nht_scene_units_per_metre"]
            ).astype(np.float32)
    else:
        for key, row in by_id.items():
            proxy_paths[key] = inputs / (key + ".npy")
            distances[key] = prepare_geometry_proxy(row, scene, proxy_paths[key])
    render_views = []
    for effect, recipes in candidates.items():
        for label, recipe in recipes.items():
            for key, row in by_id.items():
                weather = row["edit"]["weather"]
                if weather["kind"] == effect or grid_proxy is not None:
                    view = vendor_view(row, scene, proxy_paths[key])
                    render_views.append(
                        {
                            **view,
                            "id": f"{label}-{key}",
                            "weather": {**weather, "kind": effect},
                            "recipe": recipe,
                        }
                    )
    high_report = None
    batches = []
    if dense_probe:
        high = [view for view in render_views if view["id"].startswith("fog-upstream-")]
        ordered = [high[0], high[-1]]
        high_ids = {view["id"] for view in ordered}
        high_report = render_layers(
            vendor, work / "dense-fog", scene["vendor_scene"], ordered
        )
        render_views = [view for view in render_views if view["id"] not in high_ids]
        batches.append((high_report, "dense-fog"))
    sweep_report = render_layers(
        vendor, work / "render", scene["vendor_scene"], render_views
    )
    batches.append((sweep_report, "render"))
    measurements = []
    for render, folder in batches:
        for frame in render["views"]:
            score_start = monotonic()
            label, key = frame["id"].rsplit("-", 1)
            anchor = frozen_anchors[key]
            jpeg, _ = views.a0(by_id[key])
            if anchor["a0_jpeg_sha256"] != by_id[key]["a0_jpeg"]["sha256"]:
                raise ValueError(f"Anchor and frozen A0 hash differ for {key}.")
            output = images / (frame["id"] + ".jpg")
            t, _ = compose_jpeg(jpeg, work / folder / "layers" / frame["file"], output)
            compose_seconds = monotonic() - score_start
            masks = _read_masks(anchor_root, anchor)
            court = np.logical_or.reduce(
                [m for name, m in masks.items() if name.startswith("court-")]
            )
            a0 = linear_rgb(jpeg, IMAGE_SIZE)
            edited = linear_rgb(output.read_bytes(), IMAGE_SIZE)
            patches = [
                name
                for name in masks
                if name.startswith("court-") or name.endswith("_candidate")
            ]
            colors = measure_color(
                a0,
                edited,
                masks,
                patches,
                float(srgb_to_linear(np.array(2.0 / 255))),
                anchor["rois"],
            )
            geometry = measure_points(
                edited @ LUMINANCE,
                anchor["points"],
                fit_settings,
                IMAGE_SIZE,
                reference_luminance=a0 @ LUMINANCE,
            )
            matching = label.startswith(by_id[key]["edit"]["weather"]["kind"] + "-")
            metrics = (
                measure_weather(a0, edited, t, distances[key], masks)
                if grid_proxy is not None
                else None
            )
            measurements.append(
                {
                    **frame,
                    "base_sample_id": key,
                    "candidate": label,
                    "ordinal": ordinals[key],
                    "assigned_strength": by_id[key]["edit"]["weather"]["strength"],
                    "effect_matches_assignment": matching,
                    "jpeg_bytes": output.stat().st_size,
                    "jpeg_sha256": file_sha256(output),
                    "compose_seconds": compose_seconds,
                    "geometry": geometry_summary(geometry),
                    "geometry_points": geometry,
                    "color": colors,
                    "attenuation": _measure_attenuation(t, distances[key], court),
                    "weather_metrics": metrics,
                }
            )
    result = {
        "proxy": "diagnostic_two_court_planes"
        if grid_proxy is None
        else "shared_weather_proxy_v1",
        "proxy_manifest_sha256": GRID_PROXY_SHA if grid_proxy is not None else None,
        "view_manifest_sha256": views.sha,
        "qa_anchors_sha256": QA_ANCHORS_SHA,
        "scene": scene,
        "geometry_rule": GEOMETRY_RULE,
        "candidate_settings": candidates,
        "strength_status": "pending",
        "views": measurements,
        "dense_fog_render": high_report,
        "sweep_render": sweep_report,
        "wall_seconds": monotonic() - started,
        "forecast": production_forecast(measurements, candidates),
    }
    if grid_proxy is not None:
        result["schema"] = "court_weather_sun_w1_grid_qa_v1"
        result["build_sha256"] = verified_weatheredit_build(vendor)["build_sha256"]
        result["gates"] = {
            label: grid_geometry_gate(
                [row for row in measurements if row["candidate"] == label]
            )
            for recipes in candidates.values()
            for label in recipes
        }
    save_json_atomic(result, work / "calibration.json")
    return result


def production_forecast(
    rows: list[dict[str, Any]], candidates: dict[str, Any] = CANDIDATES
) -> dict[str, Any]:
    """Scale the per-view candidate envelope over the frozen 512+512 inventory."""
    groups = {}
    for effect in ("rain", "fog"):
        times, sizes, cuda = [], [], []
        peak_used, peak_reserved, peak_allocated, max_tiles = 0, 0, 0, 0
        for candidate in candidates[effect]:
            current = [row for row in rows if row["candidate"] == candidate]
            times.append(
                [row["elapsed_seconds"] + row["compose_seconds"] for row in current]
            )
            sizes.append([row["jpeg_bytes"] for row in current])
            cuda.append([row["raster_cuda_ms"] / 1000 for row in current])
            peak_used = max(peak_used, *(row["gpu_used_mib"] for row in current))
            peak_reserved = max(
                peak_reserved, *(row["peak_reserved_bytes"] for row in current)
            )
            peak_allocated = max(
                peak_allocated, *(row["peak_allocated_bytes"] for row in current)
            )
            max_tiles = max(max_tiles, *(row["tile_overlaps"] for row in current))
        groups[effect] = {
            "frames": 512,
            "gpu_queue_wall_seconds_before_startup": [
                float(512 * np.median(group))
                for group in (min(times, key=np.median), max(times, key=np.median))
            ],
            "raster_cuda_seconds": [
                float(512 * np.median(group))
                for group in (min(cuda, key=np.median), max(cuda, key=np.median))
            ],
            "jpeg_bytes": [
                int(512 * np.median(group))
                for group in (min(sizes, key=np.median), max(sizes, key=np.median))
            ],
            "peak_sampled_gpu_mib": peak_used,
            "peak_reserved_bytes": peak_reserved,
            "peak_allocated_bytes": peak_allocated,
            "max_tile_overlaps": max_tiles,
        }
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "scene-root", "anchors", "vendor-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--ladder",
        action="store_true",
        help="Measure the thin-fog and rain intensity steps.",
    )
    mode.add_argument(
        "--grid-proxy", type=Path, help="Use the shared proxy and all 32 QA views."
    )
    args = parser.parse_args()
    if not os.getenv("TENNIS_RUN_ID"):
        parser.error("Submit the smoke through training queue.")
    start = monotonic()
    work = args.output.resolve()
    work.mkdir(parents=True, exist_ok=False)
    vendor = args.vendor_root.resolve(strict=True)
    build = verified_weatheredit_build(vendor)
    views = FrozenViews.read(args.inputs, MANIFEST_SHA)
    scene = scene_geometry(views, args.scene_root)
    fixture_seconds = None
    if not (args.ladder or args.grid_proxy is not None):
        fixture = run_fixture(vendor, work / "fixture")
        fixture_seconds = fixture["wall_seconds"]
        print(f"Known-plane fixture passed in {fixture_seconds:.2f} s", flush=True)
    result = run_calibration(
        views,
        scene,
        args.anchors,
        vendor,
        work / "b00",
        candidates=GRID
        if args.grid_proxy is not None
        else LADDER
        if args.ladder
        else CANDIDATES,
        dense_probe=not (args.ladder or args.grid_proxy is not None),
        grid_proxy=args.grid_proxy,
    )
    summary = {
        "schema": "court_weather_sun_weatheredit_smoke_v1",
        "job_id": os.environ["TENNIS_RUN_ID"],
        "build": build,
        "fixture_seconds": fixture_seconds,
        "run_kind": "shared_grid"
        if args.grid_proxy is not None
        else "ladder"
        if args.ladder
        else "smoke",
        "calibration_seconds": result["wall_seconds"],
        "wall_seconds": monotonic() - start,
        "forecast": result["forecast"],
    }
    save_json_atomic(summary, work / "smoke.json")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
