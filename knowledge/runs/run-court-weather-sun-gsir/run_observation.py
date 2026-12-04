"""Launch the capture observation diagnosis against the pinned 30k GS-IR run."""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

from make_request import write_json
from run_gsir import (
    check_file,
    check_native_sources,
    check_request,
    read_json,
    sha256,
    vendor_environment,
    verify_checkout,
    verify_runtime,
)

RUN_DIR = Path(__file__).resolve().parent


def validate_inputs(
    campaign: Path,
) -> tuple[Path, Path, Path, dict[str, Any]]:
    source = read_json(RUN_DIR / "production-evidence.json", "tennis_s1_production_geometry_evidence_v1")
    production = campaign / "gsir/production-30k-v1"
    shadow = production / "shadow-30000"
    geometry = production / "geometry-30000"
    by_stage = {run["stage"]: run for run in source["queue_runs"]}
    for directory, artifact in ((shadow, "probe.json"), (geometry, "geometry.pt")):
        evidence = by_stage[directory.name]
        check_file(directory / "request.json", evidence["request_sha256"])
        check_file(directory / "receipt.json", evidence["receipt_sha256"])
        check_file(directory / artifact, evidence["output_sha256"])
    request_path = shadow / "request.json"
    request = read_json(request_path, "tennis_s1_request_v1")
    scene, _ = check_request(request)
    check_request(read_json(geometry / "request.json", "tennis_s1_request_v1"))
    check_file(production / "runtime.json", source["runtime_pin_sha256"])
    scene_root = Path(scene["inputs"]["scene_root"])
    frames = read_json(campaign / "scene/captured-splits.json", "court_weather_sun_captured_splits_v1")
    expected_ids = [row["camera_id"] for row in frames["images"] if row["split"] == "train"]
    nht_files = {item["path"]: item["sha256"] for item in scene["inputs"]["scene_files"]}
    selected = {"reconstruction/export/scene.json", "reconstruction/export/cameras.json"}
    selected.update(name for name in nht_files if name.startswith("reconstruction/export/model/"))
    for name in selected:
        check_file(scene_root / name, nht_files[name])
    nht_scene = scene_root / "reconstruction/export/scene.json"
    cameras = json.loads(nht_scene.with_name("cameras.json").read_bytes())["cameras"]
    sizes = {row["camera_id"]: (row["width"], row["height"]) for row in cameras}
    if len(expected_ids) != 429 or any(sizes[key] != (959, 539) for key in expected_ids):
        raise ValueError("The captured GS-IR and exported NHT camera inventories disagree")
    return request_path, shadow / "probe.json", nht_scene, source


def runtime(
    vendor: Path, original_pin: Path, diagnostic: str = "observation",
) -> tuple[Path, Path, dict[str, str]]:
    _, _, python = verify_runtime(vendor, read_json(original_pin, "tennis_s1_runtime_v1"))
    pins = read_json(RUN_DIR / "vendor.json", "tennis_s1_vendor_v1")[diagnostic]
    checkout = vendor / "GS-IR-observation"
    verify_checkout(checkout, pins["fork_commit"])
    check_native_sources(checkout, pins["native_build_commit"], pins["fork_commit"])
    build = vendor / "observation-wheels" / pins["native_build_commit"]
    binary, = (build / "site/diff_gaussian_rasterization").glob("_C*.so")
    wheel, = build.glob("*.whl")
    check_file(build / "build-receipt.txt", pins["receipt_sha256"])
    check_file(binary, pins["binary_sha256"])
    check_file(wheel, pins["wheel_sha256"])
    check_file(vendor / "environment/uv.lock", pins["uv_lock_sha256"])
    environment = vendor_environment(vendor, os.environ)
    environment["PYTHONPATH"] = str(build / "site")
    return checkout, python, environment


def render_nht(scene_path: Path, capture: Path, output: Path, executable: Path) -> None:
    from src.synthetic_data_generation.rendering.nht.client import NHTRenderClient
    from src.synthetic_data_generation.rendering.nht.contracts import (
        NHTRenderCommandRequest,
    )

    observation_path = capture / "observation.json"
    observation = read_json(observation_path, "tennis_s1_capture_observation_v1")
    ids = tuple(observation["selected_captures"])
    if len(ids) != 2 or not set(ids).issubset(observation["capture_ids"]):
        raise ValueError("NHT references must match the two selected capture IDs")
    request = NHTRenderCommandRequest(
        scene_path=scene_path, output_directory=output / "nht", observed_camera_ids=ids,
        executable=executable, batch_size=1, without_source_images=True,
    )
    started = perf_counter()
    result = NHTRenderClient().render(request)
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if rss > 8 * 1024**2:
        raise RuntimeError(f"NHT host peak RSS exceeded 8 GiB: {rss} KiB")
    previews = {record.camera_id: str(record.rgb_preview_path.relative_to(output)) for record in result.records}
    write_json(output / "nht-receipt.json", {
        "schema": "tennis_s1_nht_observation_v1", "argv": request.argv(),
        "previews": previews, "sha256": {key: sha256(output / path) for key, path in previews.items()},
        "capture_observation_sha256": sha256(observation_path),
        "host_peak_rss_kib": rss, "wall_s": perf_counter() - started,
        "output_bytes": sum(path.stat().st_size for path in (output / "nht").rglob("*") if path.is_file()),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "observe", "resume-nht", "nht-reference"))
    parser.add_argument("--campaign", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--output", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--nht-scene", type=Path)
    parser.add_argument("--nht-executable", required=True, type=Path)
    parser.add_argument("--capture", type=Path, help="Directory of a completed capture scan")
    parser.add_argument("--capture-sha256", help="SHA-256 of observation.json for a resumed NHT render")
    args = parser.parse_args()
    if (not args.nht_executable.is_absolute() or args.nht_executable.name != "nht-render"
            or not args.nht_executable.is_file() or not os.access(args.nht_executable, os.X_OK)):
        parser.error("--nht-executable must name the absolute path to the installed nht-render")
    if args.stage != "preflight" and not os.environ.get("TENNIS_RUN_ID"):
        raise RuntimeError("Submit the diagnosis through the shared training queue")
    if bool(args.capture) != bool(args.capture_sha256) or (args.stage == "resume-nht" and args.capture is None):
        parser.error("Resuming NHT requires --capture and --capture-sha256")
    if args.capture is not None:
        args.capture = args.capture.resolve(strict=True)
        check_file(args.capture / "observation.json", args.capture_sha256)
    capture = args.capture or args.output
    if args.stage == "nht-reference":
        if args.nht_scene is None:
            parser.error("nht-reference requires --nht-scene")
        render_nht(args.nht_scene, capture, args.output, args.nht_executable)
        return
    request, probe, nht_scene, source = validate_inputs(args.campaign)
    vendor = args.campaign / "vendor/gsir"
    checkout, python, environment = runtime(vendor, args.campaign / "gsir/production-30k-v1/runtime.json")
    if args.stage == "preflight":
        print("Pinned 30,000-update geometry, 429 captures, 32 calibration cameras, and diagnostic wheel verified")
        return
    fixed_capture = []
    nht_only = []
    if args.stage == "resume-nht":
        fixed_capture = ["--capture", str(capture), "--capture-sha256", args.capture_sha256]
        nht_only = ["--nht-only"]
    subprocess.run([
        python, "-B", "-m", "tennis_s1.observe_blockers", "--request", request, "--probe", probe,
        "--output", args.output, *nht_only, "--nht-reference-command", sys.executable, "-B",
        RUN_DIR / "run_observation.py", "nht-reference",
        "--campaign", args.campaign, "--output", args.output, "--nht-scene", nht_scene,
        "--nht-executable", args.nht_executable, *fixed_capture,
    ], cwd=checkout, env=environment, check=True)
    results = {str(path.relative_to(args.output)): sha256(path)
               for path in sorted(args.output.rglob("*")) if path.is_file()}
    write_json(args.output / "receipt.json", {
        "schema": "tennis_s1_observation_receipt_v1", "run_id": os.environ["TENNIS_RUN_ID"],
        "geometry_sha256": source["final_geometry_sha256"], "fork_commit": (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
        ),
        "files": results,
    })


if __name__ == "__main__":
    main()
