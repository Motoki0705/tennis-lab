"""Freeze QA boundary pixels and trace their direct-light casters in the GPU queue."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from diagnose_floor_apron import SUMMARY, floor_visibility, stripe_window
from make_request import reference, write_json
from production_appearance import QA_SCHEMA, checked_path, completed
from production_floor_apron import (
    A2_PLAN_SCHEMA,
    A2_RENDER,
    RENDER,
    merge_samples,
    open_plan,
    vendor_invocation,
)
from run_gsir import check_file, check_request, read_json, sha256
from s1_floor_ratio import EDITED, LUMA, PBR_LUMINANCE_FLOOR, floor_depth_regions

RUN = Path(__file__).resolve().parent
PLAN = "tennis_s1_stripe_shadow_trace_plan_v1"
RECEIPT = "tennis_s1_stripe_shadow_trace_receipt_v1"


def boundary_pixels(visibility: np.ndarray, cores: list[np.ndarray]) -> np.ndarray:
    """Mark both ends of every covered 4-neighbour crossing within a stripe."""
    lit = visibility >= 0.5
    valid = np.isfinite(visibility)
    picked = np.zeros(lit.shape, dtype=bool)
    for stripe in cores:
        usable = valid & stripe
        across_x = usable[:, :-1] & usable[:, 1:] & (lit[:, :-1] != lit[:, 1:])
        across_y = usable[:-1] & usable[1:] & (lit[:-1] != lit[1:])
        picked[:, :-1] |= across_x
        picked[:, 1:] |= across_x
        picked[:-1] |= across_y
        picked[1:] |= across_y
    return picked


def receivers(
    method: str,
    key: str,
    camera: dict,
    receiver: dict,
    a3: dict,
    a2: dict,
    a1_path: Path,
    name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if method == "a1":
        with np.load(a1_path, allow_pickle=False) as raw:
            points = raw["points_nht"]
            tags = floor_depth_regions(
                points, raw["support"], raw["shadow_coverage"], camera, receiver
            )
            edited = (tags == EDITED) & (
                (raw["no_edit_pbr"] @ LUMA) >= PBR_LUMINANCE_FLOOR
            )
            covered = raw["support"] & raw["shadow_coverage"]
            visibility = np.where(covered, raw["shadow_visibility"], np.nan)
        return visibility, np.arange(visibility.size), points.reshape(-1, 3), edited
    with (
        np.load(checked_path(a3["receivers"][key]), allow_pickle=False) as prepared,
        np.load(
            checked_path(a2["receivers"][key]), allow_pickle=False
        ) as prior_receivers,
        np.load(checked_path(a3["views"][name]), allow_pickle=False) as new,
        np.load(checked_path(a2["views"][name]), allow_pickle=False) as prior,
    ):
        indices, old_rows = prepared["indices"], prepared["a2_row"]
        tags = prepared["regions"]
        reused = old_rows >= 0
        points = np.empty((len(indices), 3), dtype=np.float32)
        points[~reused] = prepared["points_nht"]
        points[reused] = prior_receivers["points_nht"][old_rows[reused]]
        samples = merge_samples(old_rows, new, prior)
    visibility = floor_visibility(tags.shape, indices, samples)
    edited = np.zeros_like(tags, dtype=bool)
    edited.ravel()[indices] = (
        (tags.ravel()[indices] == EDITED)
        & samples["ambient_coverage"]
        & samples["shadow_coverage"]
        & ((samples["capture"] @ LUMA) >= PBR_LUMINANCE_FLOOR)
    )
    return visibility, indices, points, edited


def intersection_rows(
    a0: np.ndarray,
    anchor: dict,
    evaluated: dict,
    settings: Any,
    visibility: np.ndarray,
    method: str,
    view_index: int,
) -> list[dict[str, Any]]:
    rows = []
    width = a0.shape[1]
    for point, measured in zip(anchor["points"], evaluated["points"], strict=True):
        if (point["physical_index"], point["a0_xy"]) != (
            measured["physical_index"],
            measured["a0_xy"],
        ):
            raise ValueError("The measurement must identify the frozen stripe anchor")
        missing = measured["vendor_xy"] is None
        if point["a0_xy"] is None or (method == "a1" and not missing):
            continue
        box, cores = stripe_window(a0, point, settings)
        ys, xs = np.nonzero(boundary_pixels(visibility[box], cores))
        pixels = (ys + box[0].start) * width + xs + box[1].start
        if method == "a3" and not missing and not pixels.size:
            continue
        rows.append(
            {
                "view_index": view_index,
                "physical_index": point["physical_index"],
                "physical_name": point["physical_name"],
                "a0_xy": measured["a0_xy"],
                "missing": missing,
                "reason": measured["reason"],
                "window_xyxy": [box[1].start, box[0].start, box[1].stop, box[0].stop],
                "pixels": pixels.tolist(),
            }
        )
    return rows


def prepare(a3_path: Path, a3_sha: str, output: Path) -> Path:
    plan, base, base_path = open_plan(a3_path, a3_sha)
    from frozen_views import IMAGE_SIZE, FrozenViews
    from qa_anchors import LUMINANCE, FitSettings
    from qa_metrics import linear_rgb

    previous = read_json(checked_path(plan["a2_plan"]), A2_PLAN_SCHEMA)
    diagnostic = read_json(RUN / "floor-apron-qa-evidence.json", SUMMARY)
    if diagnostic["plan_sha256"] != a3_sha:
        raise ValueError("This diagnostic must use the measured A3 plan")
    qa = a3_path.parent / "qa"
    trace_a3 = qa / "irradiance-receipt.json"
    check_file(trace_a3, diagnostic["inputs"]["a3_irradiance_receipt"])
    a3 = read_json(trace_a3, RENDER)
    a2 = read_json(checked_path(plan["a2_calibration"]), A2_RENDER)
    a1, request_a1 = completed(base_path.parent, "qa", base)
    request_path = checked_path(a3["request"])
    request = read_json(request_path, "tennis_s1_request_v1")
    scene, _ = check_request(request)
    for key in ("material", "shadow", "lights", "views", "split"):
        if request[key] != request_a1[key]:
            raise ValueError(f"A1 and A3 changed the shared {key}")
    if request["shadow"]["depth_bias_texels"] != 2:
        raise ValueError("Only the approved production shadow maps can be traced")
    reports = {}
    for method, path, expected in (
        (
            "a1",
            checked_path(previous["a1_diagnosis"]).with_name("geometry-qa.json"),
            diagnostic["inputs"]["a1_qa"],
        ),
        ("a3", qa / "geometry-qa.json", diagnostic["report_sha256"]),
    ):
        check_file(path, expected)
        reports[method] = read_json(path, QA_SCHEMA)
    anchors_path = checked_path(base["anchors"])
    anchors = json.loads(anchors_path.read_bytes())
    manifest = checked_path(base["manifest"])
    frozen = FrozenViews.read(manifest.parent, base["manifest"]["sha256"])
    for report in reports.values():
        if (report["view_manifest_sha256"], report["anchors_sha256"]) != (
            frozen.sha,
            sha256(anchors_path),
        ):
            raise ValueError("The scored anchors do not match the frozen calibration")
    settings = FitSettings(**anchors["fit_settings"])
    cameras_path = Path(base["config"]["scene"]) / "cameras/calibration.json"
    check_file(cameras_path, scene["files"]["cameras/calibration.json"])
    cameras = read_json(cameras_path, "court_weather_sun_cameras_v1")["cameras"]
    receiver = read_json(
        checked_path(request["shadow"]["receiver_plan"]),
        "tennis_s1_shadow_receivers_v1",
    )
    existing = {
        method: {
            (row["base_sample_id"], row["physical_index"]): any(
                row["shadow_boundary_by_stripe"]
            )
            for row in diagnostic["methods"][method]["missing_boundaries"]
        }
        for method in reports
    }
    inventory = []
    for i, (frozen_row, pair, anchor, camera) in enumerate(
        zip(
            frozen.calibration(),
            request["views"],
            anchors["views"],
            cameras,
            strict=True,
        )
    ):
        key, light = pair["base_sample_id"], pair["light_id"]
        if {
            key,
            frozen_row["base_sample_id"],
            anchor["base_sample_id"],
            camera["base_sample_id"],
        } != {key}:
            raise ValueError("Camera, light and stripe order changed")
        if not reports["a3"]["views"][i]["geometry"]["a0_anchors"]:
            continue
        a0 = linear_rgb(frozen.a0(frozen_row)[0], IMAGE_SIZE) @ LUMINANCE
        name = f"{key}--{light}.npz"
        for method, report in reports.items():
            scored = report["views"][i]
            if scored["base_sample_id"] != key:
                raise ValueError("A scored frame no longer matches its frozen camera")
            if method == "a1" and not scored["geometry"]["vendor_missing"]:
                continue
            a1_raw = base_path.parent / "qa/render" / name
            if method == "a1":
                check_file(a1_raw, a1["output_files"][f"render/{name}"])
            visibility, available, xyz, edited = receivers(
                method, key, camera, receiver, a3, a2, a1_raw, name
            )
            rows = intersection_rows(
                a0, anchor, scored, settings, visibility, method, i + 1
            )
            for row in rows:
                if row["missing"] and bool(row["pixels"]) != existing[method].pop(
                    (key, row["physical_index"])
                ):
                    raise ValueError(
                        "The selected shadow boundaries must reproduce the original missing-point diagnosis"
                    )
            if not rows:
                continue
            pixels = np.unique(
                np.asarray(
                    [idx for row in rows for idx in row["pixels"]], dtype=np.int64
                )
            )
            selected = available.searchsorted(pixels)
            if not np.array_equal(available[selected], pixels):
                raise ValueError("A boundary endpoint has no saved receiving point")
            npz = output / "receivers" / f"{method}--{name}"
            npz.parent.mkdir(parents=True, exist_ok=True)
            with npz.open("xb") as stream:
                np.savez(
                    stream,
                    pixels=pixels,
                    points_nht=xyz[selected],
                    visibility=visibility.ravel()[pixels],
                    edited=edited.ravel()[pixels],
                )
            inventory.append(
                {"method": method, **pair, "probe": reference(npz), "points": rows}
            )
    if any(existing.values()):
        raise ValueError("Missing anchors were omitted from the trace request")
    observation = read_json(
        RUN / "observation-evidence.json", "tennis_s1_capture_observation_evidence_v1"
    )
    baseline = read_json(
        RUN / "shadow-v2-baseline-evidence.json",
        "tennis_s1_shadow_v2_baseline_evidence_v1",
    )
    if baseline["measurement"]["geometry_sha256"] != observation["geometry_sha256"]:
        raise ValueError(
            "The v2 caster IDs and capture weights use different geometries"
        )
    obs = base_path.parent.parent / "observation-v1/arrays.npz"
    old_geometry = base_path.parent.parent / "shadow-v2-baseline-v1/samples.npz"
    check_file(obs, observation["capture_arrays_sha256"])
    check_file(old_geometry, baseline["receipt"]["files"]["samples.npz"])
    check_file(Path(request["material"]["path"]), request["material"]["sha256"])
    target = output / "plan.json"
    write_json(
        target,
        {
            "schema": PLAN,
            "a3_plan": reference(a3_path),
            "render": reference(request_path),
            "anchors": reference(anchors_path),
            "qa_report": reference(qa / "geometry-qa.json"),
            "a3_dir": str(qa / "edited"),
            "sources": [
                reference(RUN / name)
                for name in (
                    "trace_stripe_shadows.py",
                    "trace_stripe_shadows_gpu.py",
                    "diagnose_floor_apron.py",
                )
            ],
            "v2_samples": reference(old_geometry),
            "observation": reference(obs),
            "geometry_sha256": observation["geometry_sha256"],
            "views": inventory,
            "paired_total": reports["a3"]["geometry"]["paired"],
        },
    )
    print(f"{sha256(target)}  {target}")
    return target


def execute(path: Path, plan_sha: str, preflight: bool) -> None:
    check_file(path, plan_sha)
    plan = read_json(path, PLAN)
    for ref in [
        plan["render"],
        plan["v2_samples"],
        plan["observation"],
        *plan["sources"],
    ]:
        checked_path(ref)
    apr, base, _ = open_plan(checked_path(plan["a3_plan"]), plan["a3_plan"]["sha256"])
    checkout, python, vendor = vendor_invocation(apr, base)
    environment = vendor["environment"]
    environment["PYTHONPATH"] = os.pathsep.join(
        (environment["PYTHONPATH"], str(checkout))
    )
    if preflight:
        from shutil import which

        if not python.is_file() or not which("nvidia-smi", path=environment["PATH"]):
            raise ValueError("The queue interpreter or GPU monitor is unavailable")
        print(
            f"Verified {python}, frozen GS-IR {vendor['fork_commit']} and {len(plan['views'])} traces"
        )
        return
    if not os.environ.get("TENNIS_RUN_ID"):
        raise RuntimeError("Submit the caster trace through the shared GPU queue")
    output = path.parent / "traced"
    subprocess.run(
        [python, "-B", RUN / "trace_stripe_shadows_gpu.py", path, output],
        cwd=checkout,
        env=environment,
        check=True,
    )
    files = [row["probe"] for row in plan["views"]]
    outputs = {f"{row['method']}--{row['base_sample_id']}.npz" for row in plan["views"]}
    if (
        len(files) != len(outputs)
        or {file.name for file in output.glob("*.npz")} != outputs
    ):
        raise ValueError("The caster-trace output is incomplete")
    write_json(
        output / "receipt.json",
        {
            "schema": RECEIPT,
            "plan_sha256": plan_sha,
            "run_id": os.environ["TENNIS_RUN_ID"],
            "fork_commit": vendor["fork_commit"],
            "wheel_sha256": vendor["wheel_sha256"],
            "metrics": reference(output / "metrics.jsonl"),
            "outputs": {name: reference(output / name) for name in sorted(outputs)},
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    select = actions.add_parser("prepare")
    select.add_argument("--a3-plan", type=Path, required=True)
    select.add_argument("--a3-plan-sha256", required=True)
    select.add_argument("--output", type=Path, required=True)
    run = actions.add_parser("trace")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--plan-sha256", required=True)
    run.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.a3_plan.resolve(), args.a3_plan_sha256, args.output.resolve())
    else:
        execute(args.plan.resolve(), args.plan_sha256, args.preflight)


if __name__ == "__main__":
    main()
