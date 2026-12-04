"""Run the pinned B00 GS-IR appearance stages through the shared queue."""

from __future__ import annotations

import argparse
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

from make_request import reference, write_json
from production_geometry import geometry_receipt
from run_gsir import (
    check_bundle,
    check_file,
    check_request,
    execute,
    read_json,
    sha256,
    verify_runtime,
    verify_shadow_checkout,
)

RUN = Path(__file__).resolve().parent
REPO = RUN.parents[2]
PLAN_SCHEMA = "tennis_s1_appearance_plan_v1"
RECEIPT_SCHEMA = "tennis_s1_stage_receipt_v1"
QA_RECEIPT_SCHEMA = "tennis_s1_appearance_qa_receipt_v1"
QA_SCHEMA = "court_weather_sun_qa_metrics_v2"
ANCHORS_SHA = "b16ac69a66db63d2f4bcddfa5e180edfb5d6585263e3a56468bb8644a66e8984"
QA_MODULES = ("qa_metrics.py", "geometry_qa.py", "qa_anchors.py", "frozen_views.py", "composite.py")
DEPTH_BIAS_TEXELS = 2
BAKE_BATCH = 8192
MATERIAL_BATCH = 2000
RENDER_BATCH = 256


def checked_path(ref: dict[str, str]) -> Path:
    path = Path(ref["path"])
    check_file(path, ref["sha256"])
    return path


def frozen_stages(cells: int, steps: int, edit_count: int) -> dict[str, dict[str, Any]]:
    bakes = {
        f"bake-{start:05d}": {"stage": "bake", "start": start, "stop": min(start + BAKE_BATCH, cells)}
        for start in range(0, cells, BAKE_BATCH)
    }
    materials = {
        f"material-{stop:05d}": {"stage": "material", "start": stop - MATERIAL_BATCH, "stop": stop}
        for stop in range(MATERIAL_BATCH, steps + 1, MATERIAL_BATCH)
    }
    renders = {
        f"render-{start:04d}": {"stage": "relight", "start": start, "stop": min(start + RENDER_BATCH, edit_count)}
        for start in range(0, edit_count, RENDER_BATCH)
    }
    return {**bakes, "bake-join": {"stage": "bake_join"}, **materials,
            "qa": {"stage": "relight"}, **renders}


def preflight(args: argparse.Namespace) -> None:
    known = read_json(RUN / "production-evidence.json", "tennis_s1_production_geometry_evidence_v1")
    bias_path = RUN / "shadow-v2-bias-evidence.json"
    bias = read_json(bias_path, "tennis_s1_shadow_v2_bias_evidence_v1")
    vendor_pins = read_json(RUN / "vendor.json", "tennis_s1_vendor_v1")
    production = args.campaign / "gsir/production-30k-v1"
    geometry_dir = production / "geometry-30000"
    pin = production / "runtime.json"
    check_file(pin, known["runtime_pin_sha256"])
    runtime = read_json(pin, "tennis_s1_runtime_v1")
    vendor = args.campaign / "vendor/gsir"
    verify_runtime(vendor, runtime)
    shadow_pin = vendor_pins["shadow_v2"]
    verify_shadow_checkout(vendor, shadow_pin)
    view_sha = known["view_manifest_sha256"]
    geometry = geometry_receipt(geometry_dir, 30000, sha256(pin), view_sha)
    shadow_path = production / "shadow-30000/request.json"
    check_file(shadow_path, known["queue_runs"][-1]["request_sha256"])
    shadow_request = read_json(shadow_path, "tennis_s1_request_v1")
    check_request(shadow_request)
    geometry_path = geometry_dir / "geometry.pt"
    checkpoint = shadow_request["geometry"]
    cells = known["zero_median_weather_box_blockers"]["cpu_diagnostic"]["ao_cells_native"]
    config = read_json(geometry_dir / "request.json", "tennis_s1_request_v1")["config"]
    material_steps = config["schedule"]["material_steps"]
    result = bias["measurement"]
    chosen = [row for row in result["candidates"] if row["decision"] == "passed"]
    if (
        Path(checkpoint["path"]) != geometry_path
        or checkpoint["sha256"] != geometry["output_files"]["geometry.pt"]
        or checkpoint["sha256"] != known["queue_runs"][-2]["output_sha256"]
        or config != shadow_request["config"]
        or config["bake"]["resolution"] != 64
        or config["bake"]["cubemap_px"] != 256
        or material_steps != 10000
        or not 0 < cells <= 64**3
        or result["decision"] != "passed"
        or result["selected_texels"] != DEPTH_BIAS_TEXELS
        or result["geometry_sha256"] != known["final_geometry_sha256"]
        or bias["receipt"]["fork_commit"] != shadow_pin["fork_commit"]
        or bias["metrics"]["input_request_sha256"] != sha256(shadow_path)
        or not chosen
        or min(row["texels"] for row in chosen) != DEPTH_BIAS_TEXELS
    ):
        raise ValueError("The selected bias and production inputs must match the completed 30k geometry")
    checked_path(checkpoint)

    manifest_path = args.inputs / "view-manifest.json"
    check_file(manifest_path, view_sha)
    manifest = read_json(manifest_path, "court_weather_sun_view_manifest_v1")
    check_file(args.anchors, ANCHORS_SHA)
    anchors = read_json(args.anchors, "court_weather_sun_qa_anchors_v1")
    if anchors["view_manifest_sha256"] != view_sha or sum(row["adopted"] for row in anchors["views"]) != 88:
        raise ValueError("QA must use the frozen 88 A0 anchors")
    scene, lights = check_bundle(
        Path(config["scene"]), config["scene_sha256"], Path(config["light_root"]), config["lighting_sha256"],
    )
    assignments = {}
    for split, count in (("calibration", 32), ("train", 1024)):
        assigned = lights["assignments"][split]
        ids = [row["base_sample_id"] for row in assigned]
        source_ids = [
            row["base_sample_id"] for row in manifest["samples"][split] if split == "calibration" or row["edit"]
        ]
        if len(ids) != count or len(set(ids)) != count or ids != source_ids:
            raise ValueError(f"{split}: requests must preserve the frozen view order and IDs")
        camera_name = f"cameras/{split}.json"
        check_file(Path(config["scene"]) / camera_name, scene["files"][camera_name])
        for light_id in {row["light_id"] for row in assigned}:
            name = f"lights/{light_id}.json"
            check_file(Path(config["light_root"]) / name, lights["files"][name])
        assignments[split] = assigned
    if [row["base_sample_id"] for row in anchors["views"]] != [
        row["base_sample_id"] for row in assignments["calibration"]
    ]:
        raise ValueError("QA anchors and calibration rendering require the same order")

    write_json(args.plan, {
        "schema": PLAN_SCHEMA, "vendor": str(vendor), "runtime": reference(pin),
        "config": config, "geometry": checkpoint, "geometry_sha256": known["final_geometry_sha256"],
        "bake_cells": cells, "bias_evidence": reference(bias_path),
        "shadow": {**shadow_request["shadow"], "depth_bias_texels": DEPTH_BIAS_TEXELS},
        "fit_fork": runtime["gsir"]["commit"], "render_fork": shadow_pin["fork_commit"],
        "rasterizer_overlay_sha256": shadow_pin["wheel_sha256"],
        "manifest": reference(manifest_path), "anchors": reference(args.anchors),
        "qa_modules": [reference(args.qa_source / name) for name in QA_MODULES],
        "readiness": reference(args.foundation / "readiness.py"),
        "launcher": [reference(RUN / name) for name in ("production_appearance.py", "run_gsir.py")],
        "assignments": assignments, "stages": frozen_stages(cells, material_steps, len(assignments["train"])),
    })
    print(f"Verified {cells} AO cells, {material_steps} material updates, 32 QA views and 1,024 edited IDs")


def completed(root: Path, label: str, plan: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    stage = plan["stages"][label]
    directory = root / label
    receipt = read_json(directory / "receipt.json", RECEIPT_SCHEMA)
    request = read_json(directory / "request.json", "tennis_s1_request_v1")
    check_file(directory / "request.json", receipt["request_sha256"])
    metrics = directory / "metrics.jsonl"
    check_file(metrics, receipt["metrics_sha256"])
    measured = json.loads(metrics.read_bytes())
    operation = stage["stage"]
    if (
        receipt["stage"] != request["stage"] or request["stage"] != operation
        or not receipt["run_id"]
        or request["config"] != plan["config"]
        or receipt["runtime_lock_sha256"] != plan["runtime"]["sha256"]
        or receipt["view_manifest_sha256"] != plan["manifest"]["sha256"]
        or measured["status"] != "completed"
        or measured["stage"] != operation
    ):
        raise ValueError(f"{label}: missing a successful stage with the frozen inputs")
    fork = plan["render_fork"] if operation == "relight" else plan["fit_fork"]
    if receipt["gsir_commit"] != fork:
        raise ValueError(f"{label}: fork differs from the pinned runtime")
    if operation == "relight":
        split, views = render_views(label, plan)
        if (
            request["shadow"] != plan["shadow"]
            or receipt["rasterizer_overlay_sha256"] != plan["rasterizer_overlay_sha256"]
            or request["split"] != split or request["views"] != views or request["qa"] != (label == "qa")
        ):
            raise ValueError(f"{label}: relight did not preserve the approved bias and frozen views")
    if operation in ("bake", "bake_join") and (
        measured["total_occupied"] != plan["bake_cells"]
        or (operation == "bake" and (measured["start"], measured["stop"]) != (stage["start"], stage["stop"]))
    ):
        raise ValueError(f"{label}: AO output does not cover the expected occupied-cell range")
    if operation == "material" and (
        measured["last_step"] != stage["stop"] or measured["first_step"] != stage["start"] + 1
        or measured["geometry_sha256"] != plan["geometry_sha256"]
        or measured["captures_available"] != 429
    ):
        raise ValueError(f"{label}: material output does not preserve the expected updates or geometry")
    return receipt, request


def stage_file(root: Path, label: str, filename: str, plan: dict[str, Any]) -> dict[str, str]:
    receipt, request = completed(root, label, plan)
    path = (root / label / filename).resolve()
    ref = {"path": str(path), "sha256": receipt["output_files"][filename]}
    if Path(request["output"]).resolve() != path:
        raise ValueError(f"{label}: the predecessor produced a different file")
    if receipt["stage"] == "material":
        ref["stage"] = "material"
    checked_path(ref)
    return ref


def validate_calibration(
    root: Path, plan: dict[str, Any], render: dict[str, Any], report: Path,
) -> dict[str, Any]:
    path = checked_path(plan["manifest"])
    views = read_json(path, "court_weather_sun_view_manifest_v1")["samples"]["calibration"]
    result = read_json(report, QA_SCHEMA)
    validator = runpy.run_path(str(checked_path(plan["readiness"])))["check_geometry_qa"]
    validator(result, views, plan["manifest"]["sha256"])
    light_by_id = {row["base_sample_id"]: row["light_id"] for row in plan["assignments"]["calibration"]}
    for row in result["views"]:
        key = row["base_sample_id"]
        name = f"{key}--{light_by_id[key]}--no-edit-pbr.jpg"
        expected = render["jpeg_publication"][name]
        if row["vendor_sha256"] != expected:
            raise ValueError(f"{key}: QA did not inspect the rendered PBR control")
        check_file(root / "qa" / "jpeg" / name, expected)
    return result


def require_qa_pass(root: Path, plan: dict[str, Any], plan_sha: str) -> None:
    receipt_path = root / "qa" / "qa-pass.json"
    if not receipt_path.is_file():
        raise ValueError("Production rendering requires a completed, passing 32-view QA receipt")
    receipt = read_json(receipt_path, QA_RECEIPT_SCHEMA)
    report = root / "qa" / "no-edit-qa.json"
    if receipt["plan_sha256"] != plan_sha or receipt["passed"] is not True:
        raise ValueError("QA approval does not identify this production attempt")
    check_file(root / "qa" / "receipt.json", receipt["render_receipt_sha256"])
    check_file(report, receipt["report_sha256"])
    render, _ = completed(root, "qa", plan)
    validate_calibration(root, plan, render, report)


def render_views(label: str, plan: dict[str, Any]) -> tuple[str, list[dict[str, str]]]:
    if label == "qa":
        return "calibration", plan["assignments"]["calibration"]
    stage = plan["stages"][label]
    return "train", plan["assignments"]["train"][stage["start"]:stage["stop"]]


def run_stage(label: str, plan_path: Path, plan_sha: str) -> None:
    if not os.environ.get("TENNIS_RUN_ID"):
        raise RuntimeError("Submit GS-IR production through the shared GPU queue")
    check_file(plan_path, plan_sha)
    plan = read_json(plan_path, PLAN_SCHEMA)
    root = plan_path.parent
    stage = plan["stages"][label]
    operation = stage["stage"]
    for ref in plan["launcher"]:
        checked_path(ref)
    if label.startswith("render-"):
        require_qa_pass(root, plan, plan_sha)
        for previous in plan["stages"]:
            if previous == label:
                break
            if previous.startswith("render-"):
                completed(root, previous, plan)

    directory = root / label
    request = {"schema": "tennis_s1_request_v1", "stage": operation, "config": plan["config"]}
    if operation == "bake":
        checked_path(plan["geometry"])
        request.update(geometry=plan["geometry"], start=stage["start"], limit=stage["stop"] - stage["start"],
                       output=str(directory / "chunk.pt"))
    elif operation == "bake_join":
        checked_path(plan["geometry"])
        chunks = [stage_file(root, name, "chunk.pt", plan) for name in plan["stages"] if name.startswith("bake-")
                  and plan["stages"][name]["stage"] == "bake"]
        request.update(geometry=plan["geometry"], chunks=chunks, output=str(directory / "ao.pt"))
    elif operation == "material":
        ao = stage_file(root, "bake-join", "ao.pt", plan)
        checked_path(plan["geometry"])
        request.update(geometry=plan["geometry"], bake=ao, stop_after_step=stage["stop"],
                       output=str(directory / "material.pt"))
        if stage["start"]:
            request["resume"] = stage_file(root, f"material-{stage['start']:05d}", "material.pt", plan)
    else:
        steps = plan["config"]["schedule"]["material_steps"]
        ao = stage_file(root, "bake-join", "ao.pt", plan)
        material = stage_file(root, f"material-{steps:05d}", "material.pt", plan)
        split, views = render_views(label, plan)
        request.update(material=material, bake=ao, split=split, views=views, qa=(label == "qa"),
                       shadow=plan["shadow"], lights=str(Path(plan["config"]["light_root"]) / "lights"),
                       output=str(directory / "render"))

    request_path = directory / "request.json"
    write_json(request_path, request)
    execute(argparse.Namespace(
        request=request_path, request_sha256=sha256(request_path), vendor=Path(plan["vendor"]),
        pin=checked_path(plan["runtime"]), metrics=directory / "metrics.jsonl", receipt=directory / "receipt.json",
    ))
    receipt, _ = completed(root, label, plan)
    if label == "qa":
        inputs = checked_path(plan["manifest"]).parent
        anchors = checked_path(plan["anchors"])
        qa_script, *_ = [checked_path(ref) for ref in plan["qa_modules"]]
        control = directory / "no-edit-pbr"
        control.mkdir()
        for row in request["views"]:
            key = row["base_sample_id"]
            name = f"{key}--{row['light_id']}--no-edit-pbr.jpg"
            jpeg = directory / "jpeg" / name
            check_file(jpeg, receipt["jpeg_publication"][name])
            (control / f"{key}.jpg").hardlink_to(jpeg)
        report = directory / "no-edit-qa.json"
        subprocess.run(
            [sys.executable, "-B", qa_script, "--inputs", inputs, "--view-manifest-sha256", plan["manifest"]["sha256"],
             "--anchors", anchors, "--vendor-dir", control, "--vendor-format", "jpeg", "--output", report],
            cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)}, check=True,
        )
        validate_calibration(root, plan, receipt, report)
        write_json(directory / "qa-pass.json", {
            "schema": QA_RECEIPT_SCHEMA, "passed": True, "plan_sha256": plan_sha,
            "render_receipt_sha256": sha256(directory / "receipt.json"), "report_sha256": sha256(report),
        })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    prepare = actions.add_parser("preflight")
    for name in ("campaign", "inputs", "anchors", "qa-source", "foundation", "plan"):
        prepare.add_argument(f"--{name}", required=True, type=lambda path: Path(path).resolve())
    stage = actions.add_parser("stage")
    stage.add_argument("--name", required=True)
    stage.add_argument("--plan", required=True, type=lambda path: Path(path).resolve())
    stage.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    if args.action == "preflight":
        preflight(args)
    else:
        run_stage(args.name, args.plan, args.plan_sha256)


if __name__ == "__main__":
    main()
