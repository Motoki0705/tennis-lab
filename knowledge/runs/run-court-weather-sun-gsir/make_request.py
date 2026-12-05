"""Freeze a GS-IR runtime and create requests for the staged GPU measurements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from run_gsir import check_bundle, read_json, sha256, verify_runtime, write_once


def write_json(path: Path, value: object) -> None:
    write_once(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def reference(path: Path, stage: str | None = None) -> dict[str, str]:
    path = path.resolve()
    value = {"path": str(path), "sha256": sha256(path)}
    if stage is not None:
        value["stage"] = stage
    return value


def runtime(vendor: Path, output: Path, wheels_from: str | None) -> None:
    source = read_json(Path(__file__).with_name("vendor.json"), "tennis_s1_vendor_v1")
    gsir = source["gsir"]["identity"]
    nvd = source["nvdiffrast"]["identity"]
    wheel_commit = wheels_from or gsir["commit"]
    wheel_dir = vendor / "wheels" / wheel_commit
    wheels = sorted(wheel_dir.glob("*.whl"))
    if len(wheels) != 5:
        raise ValueError("The build must supply the five expected extension wheels")
    value = {
        "schema": "tennis_s1_runtime_v1",
        "gsir": gsir,
        "nvdiffrast": nvd,
        "build": {
            "source_commit": wheel_commit,
            "uv_lock_sha256": sha256(vendor / "environment/uv.lock"),
            "receipt_sha256": sha256(wheel_dir / "build-receipt.txt"),
            "wheels": {wheel.name: sha256(wheel) for wheel in wheels},
        },
    }
    verify_runtime(vendor, value)
    write_json(output, value)


def benchmark_render_views(assigned: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Use up to two frozen stress views per sun angle with the original order."""
    counts: dict[str, int] = {}
    chosen = []
    for row in assigned:
        group = row["light_id"].rsplit("-i", 1)[0]
        counts[group] = counts.get(group, 0) + 1
        if counts[group] <= 2:
            chosen.append(row)
    if len(counts) != 12:
        raise ValueError("Stress timings require all twelve sun angles")
    return chosen


def shadow_comparison_views(assigned: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the prior 45°/75° probes and add one frozen view per remaining angle."""
    previous = [assigned[i * (len(assigned) - 1) // 3] for i in range(4)]
    eligible = (row for row in (*previous, *assigned) if "-e45-" in row["light_id"] or "-e75-" in row["light_id"])
    chosen: dict[str, dict[str, Any]] = {}
    for row in eligible:
        chosen.setdefault(row["light_id"].rsplit("-i", 1)[0], row)
    if len(chosen) != 8:
        raise ValueError("Shadow comparison requires all eight 45°/75° angle pairs")
    ids = {row["base_sample_id"] for row in chosen.values()}
    return [row for row in assigned if row["base_sample_id"] in ids]


def request(args: argparse.Namespace) -> None:
    scene = args.campaign / "scene"
    light_root = args.campaign / "lighting"
    scene_input, light_input = check_bundle(scene, args.scene_sha256, light_root, args.lighting_sha256)
    mode, stage = args.mode, args.stage
    if (mode == "fixture") != (stage == "fixture"):
        raise ValueError("Fixture mode and stage go together")
    fixture, production = mode == "fixture", mode == "production"
    benchmark = mode == "benchmark"
    capture_ids = None
    if mode == "smoke":
        captured = read_json(scene / "captured-splits.json", "court_weather_sun_captured_splits_v1")
        training = [row["camera_id"] for row in captured["images"] if row["split"] == "train"]
        if len(training) < 4:
            raise ValueError("Native smoke requires four frozen captures")
        capture_ids = [training[i * (len(training) - 1) // 3] for i in range(4)]
    config = {
        "config_version": 1,
        "mode": mode,
        "scene": str(scene),
        "scene_sha256": args.scene_sha256,
        "light_root": str(light_root),
        "lighting_sha256": args.lighting_sha256,
        "runtime_lock_sha256": sha256(args.pin),
        "scene_units_per_metre": 1.0 if fixture else scene_input["nht_scene_units_per_metre"],
        "capture_ids": capture_ids,
        "seed": 42,
        "long_side": None,
        "schedule": {
            "geometry_steps": 30000 if production or benchmark else 2 if fixture else 16,
            "material_steps": 10000 if production or benchmark else 2 if fixture else 8,
        },
        "bake": {
            "bound": 4.5 if fixture else 3.0,
            "resolution": 64 if production else 5 if fixture else 4,
            "cubemap_px": 256 if production else 16 if fixture else 32,
            "sh_height": 256 if production else 16 if fixture else 32,
            "occlusion_distance": 0.6 if fixture else 0.4,
            "near": 0.01,
        },
        "lighting": {
            "bound": 4.5 if fixture else 3.0,
            "fit_cubemap_px": 64 if fixture else 256,
            "render_cubemap_px": 64 if fixture else 256,
        },
    }
    if benchmark:
        config["benchmark_limits"] = {"geometry": args.benchmark_geometry_limit, "material": 200}
    output = Path(args.output)
    value: dict[str, Any] = {
        "schema": "tennis_s1_request_v1",
        "config": config,
        "stage": stage,
        "output": str(output),
    }
    if stage in ("geometry", "material"):
        limit = (
            config["benchmark_limits"][stage] if benchmark
            else config["schedule"][f"{stage}_steps"]
        )
        value["stop_after_step"] = limit if args.stop_after_step is None else args.stop_after_step
        if args.resume:
            value["resume"] = reference(args.resume)
    if args.extend_from_request or args.extend_from_pin:
        if not (
            (benchmark or production) and stage == "geometry"
            and args.resume and args.extend_from_request and args.extend_from_pin
        ):
            raise ValueError("Extending a geometry benchmark requires a resume, prior request and prior pin")
        value["extend_resume"] = {
            "request": reference(args.extend_from_request),
            "runtime": reference(args.extend_from_pin),
        }
    if stage in ("material", "bake", "bake_probe", "bake_join", "shadow_probe"):
        if args.geometry is None:
            raise ValueError("Supply a completed geometry checkpoint")
        value["geometry"] = reference(args.geometry, "geometry")
    if stage in ("material", "relight"):
        if args.bake is None:
            raise ValueError("Supply a complete baked volume")
        value["bake"] = reference(args.bake)
    if stage in ("bake", "bake_probe"):
        value.update(start=args.start, limit=args.limit)
    if stage == "bake_join":
        if not args.chunks:
            raise ValueError("Supply nonoverlapping complete bake chunks in index order")
        value["chunks"] = [reference(path) for path in args.chunks]
    if stage == "relight":
        if args.material is None:
            raise ValueError("Supply a completed material checkpoint")
        value["material"] = reference(args.material, "material")
    if stage in ("fixture", "relight", "shadow_probe"):
        split = "stress" if benchmark and stage == "relight" and args.edited_timing else "calibration"
        assigned = light_input["assignments"][split]
        if fixture:
            views = [
                {"base_sample_id": key, "light_id": light_id}
                for key, light_id in zip(
                    ("fixture-0", "fixture-1", "fixture-2", "fixture-3"),
                    ("a000-e15-i100", "a180-e15-i100", "a000-e75-i100", "a180-e75-i100"),
                    strict=True,
                )
            ]
        elif split == "stress":
            views = benchmark_render_views(assigned)
        elif stage == "shadow_probe":
            views = shadow_comparison_views(assigned)
        elif mode == "smoke" or benchmark:
            views = [assigned[i * (len(assigned) - 1) // 3] for i in range(4)]
        else:
            views = assigned
        value.update(
            split=split,
            lights=str(light_root / "lights"),
            views=views,
            qa=split == "calibration",
            shadow={
                "resolution": 128 if fixture else 1024,
                "receiver_bounds": "all_gaussian_centers",
                "bias_metres": 0.025,
                "padding_scene_units": 0.04,
            },
        )
        if args.shadow_receivers:
            value["shadow"]["receiver_plan"] = reference(args.shadow_receivers)
        if (benchmark or production) and not args.shadow_receivers:
            raise ValueError("Provide the frozen calibration receiver footprint")
    if stage == "shadow_probe" and not (benchmark or production):
        raise ValueError("Court shadow probes require full-capture mode")
    write_json(args.request, value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    pin = actions.add_parser("pin")
    pin.add_argument("--vendor", type=Path, required=True)
    pin.add_argument("--output", type=Path, required=True)
    pin.add_argument("--wheels-from", help="Reuse wheels only when the native sources match this revision")
    build = actions.add_parser("stage")
    build.add_argument("--mode", choices=("fixture", "smoke", "benchmark", "production"), required=True)
    build.add_argument(
        "--stage",
        choices=("fixture", "geometry", "bake", "bake_probe", "bake_join", "material", "relight", "shadow_probe"),
        required=True,
    )
    for flag in ("campaign", "pin", "request", "output"):
        build.add_argument(f"--{flag}", type=lambda value: Path(value).resolve(), required=True)
    for flag in ("scene-sha256", "lighting-sha256"):
        build.add_argument(f"--{flag}", required=True)
    for flag in ("geometry", "bake", "material", "resume"):
        build.add_argument(f"--{flag}", type=Path)
    build.add_argument("--chunks", nargs="+", type=Path)
    build.add_argument("--stop-after-step", type=int)
    build.add_argument("--benchmark-geometry-limit", type=int, choices=(2000, 7000), default=2000)
    build.add_argument("--extend-from-request", type=Path)
    build.add_argument("--extend-from-pin", type=Path)
    build.add_argument("--start", type=int, default=0)
    build.add_argument("--limit", type=int, default=32)
    build.add_argument("--shadow-receivers", type=Path)
    build.add_argument("--edited-timing", action="store_true")
    args = parser.parse_args()
    if args.action == "pin":
        runtime(args.vendor, args.output, args.wheels_from)
    else:
        request(args)


if __name__ == "__main__":
    main()
