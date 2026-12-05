"""Score S1's diffuse floor irradiance and guard any later generation."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from diagnose_appearance_qa import score
from make_request import reference, write_json
from nht_floor_depth import DEPTH_PLAN_SCHEMA, DEPTH_RECEIPT_SCHEMA, render_depth
from production_appearance import (
    PLAN_SCHEMA,
    QA_SCHEMA,
    REPO,
    checked_path,
    completed,
)
from production_floor_ratio import (
    RATIO_PLAN_SCHEMA,
    RENDER_STAGES,
    source_request,
    validate_score,
)
from run_gsir import (
    check_file,
    check_native_sources,
    check_request,
    read_json,
    sha256,
    vendor_environment,
    verify_checkout,
    verify_runtime,
    verify_shadow_checkout,
    write_once,
)
from s1_floor_irradiance import (
    REGIONS,
    RULE,
    apply_floor_irradiance,
    floor_receivers,
)

from src.utils.data.image_record_store import encode_rgb_jpeg

RUN = Path(__file__).resolve().parent
SCHEMA = "tennis_s1_floor_irradiance_plan_v1"
GATE_SCHEMA = "tennis_s1_floor_irradiance_qa_pass_v1"


def prepare(args: argparse.Namespace, path: Path) -> None:
    depth_pin = reference(args.depth_plan)
    depth = read_json(checked_path(depth_pin), DEPTH_PLAN_SCHEMA)
    source = checked_path(depth["base"])
    base = read_json(source, PLAN_SCHEMA)
    _, template = completed(source.parent, "qa", base)
    a1 = read_json(args.a1_plan, RATIO_PLAN_SCHEMA)
    if a1["source_plan"] != depth["base"]:
        raise ValueError("A1 and A2 must use the same B00 and lighting plan")
    stages = [
        source_request(label, base, template, path.parent / label)
        for label in RENDER_STAGES
    ]
    for view_set in stages:
        check_request(view_set)
    all_edits = [row for view_set in stages for row in view_set["views"]]
    if (
        any(len(view_set["views"]) != 256 for view_set in stages)
        or all_edits != base["assignments"]["train"]
        or len({row["base_sample_id"] for row in all_edits}) != 1024
    ):
        raise ValueError("A2 requires all 1,024 frozen edited IDs exactly once")
    guard = reference(checked_path(base["readiness"]).with_name("resource_guard.py"))
    write_json(
        path,
        {
            "schema": SCHEMA,
            "rule": RULE,
            "base": depth["base"],
            "depth_plan": depth_pin,
            "depth_job": args.depth_job,
            "calibration_depth_receipt": str(path.parent / "nht-qa/depth-receipt.json"),
            "depth_guard": str(path.parent / "nht-resource.json"),
            "resource_guard": guard,
            "a1_plan": reference(args.a1_plan),
            "a1_diagnosis": reference(args.a1_plan.parent / "qa/diagnosis.json"),
            "formal_pbr_report": a1["formal_pbr_report"],
            "vendor": reference(RUN / "a2" / "vendor.json"),
            "sources": [
                reference(RUN / name)
                for name in (
                    "nht_floor_depth.py",
                    "s1_floor_irradiance.py",
                    "production_floor_irradiance.py",
                    "diagnose_floor_irradiance.py",
                    "s1_floor_ratio.py",
                    "production_floor_ratio.py",
                    "diagnose_appearance_qa.py",
                    "make_request.py",
                    "production_appearance.py",
                    "run_gsir.py",
                )
            ],
        },
    )
    plan_sha = sha256(path)
    write_json(
        path.with_name("generation-jobs.json"),
        {
            "schema": "tennis_s1_floor_irradiance_generation_jobs_v1",
            "plan_sha256": plan_sha,
            "required_receipt": str(path.parent / "qa/qa-pass.json"),
            "jobs": [
                {
                    "name": f"i2710-gsir-floor-irradiance-{label}",
                    "resource": "all",
                    "cwd": str(REPO),
                    "edited_views": 256,
                    "command": shlex.join(
                        [
                            "/usr/bin/systemd-run",
                            "--user",
                            "--scope",
                            "--quiet",
                            "-p",
                            "MemoryMax=10G",
                            "/usr/bin/timeout",
                            "--signal=TERM",
                            "--kill-after=10s",
                            "3500s",
                            "/usr/bin/env",
                            f"PYTHONPATH={REPO}",
                            "PYTHONDONTWRITEBYTECODE=1",
                            "OPENBLAS_NUM_THREADS=1",
                            "OMP_NUM_THREADS=1",
                            str(REPO / ".venv/bin/python"),
                            "-B",
                            guard["path"],
                            "--report",
                            str(path.parent / label / "resource.json"),
                            "--",
                            str(REPO / ".venv/bin/python"),
                            "-B",
                            str(Path(__file__).resolve()),
                            "stage",
                            "--plan",
                            str(path),
                            "--plan-sha256",
                            plan_sha,
                            "--name",
                            label,
                        ]
                    ),
                }
                for label in RENDER_STAGES
            ],
        },
    )
    print(f"{plan_sha}  {path}")


def require_irradiance_qa(
    directory: Path, plan_sha: str, plan: dict[str, Any], base: dict[str, Any]
) -> None:
    path = directory / "qa-pass.json"
    if not path.is_file():
        raise ValueError("Generation requires a passing A2 32-view QA receipt")
    gate = read_json(path, GATE_SCHEMA)
    if (gate["passed"], gate["rule"], gate["plan_sha256"]) != (True, RULE, plan_sha):
        raise ValueError("QA approval does not identify this A2 plan")
    check_file(Path(plan["calibration_depth_receipt"]), gate["depth_receipt_sha256"])
    check_file(directory / "irradiance-receipt.json", gate["irradiance_receipt_sha256"])
    check_file(directory / "diagnosis.json", gate["diagnosis_sha256"])
    report_path = directory / "geometry-qa.json"
    check_file(report_path, gate["report_sha256"])
    validate_score(directory, plan, base, read_json(report_path, QA_SCHEMA))


def calibration_receipt(plan: dict[str, Any]) -> Path:
    path = Path(plan["calibration_depth_receipt"])
    guard = json.loads(Path(plan["depth_guard"]).read_bytes())
    receipt = read_json(path, DEPTH_RECEIPT_SCHEMA)
    if (
        guard["job"] != plan["depth_job"]
        or guard["exit_code"] != 0
        or guard["error"] is not None
        or (receipt["run_id"] != plan["depth_job"].removesuffix(".job"))
    ):
        raise ValueError("A2 requires the successful guarded A0 depth job")
    return path


def prepare_receivers(
    request: dict[str, Any],
    base: dict[str, Any],
    depth_path: Path,
    directory: Path,
) -> dict[str, dict[str, str]]:
    scene, _ = check_request(request)
    name = f"cameras/{request['split']}.json"
    camera_file = Path(base["config"]["scene"]) / name
    check_file(camera_file, scene["files"][name])
    cameras = {
        row["base_sample_id"]: row
        for row in read_json(camera_file, "court_weather_sun_cameras_v1")["cameras"]
    }
    receiver = read_json(
        checked_path(base["shadow"]["receiver_plan"]), "tennis_s1_shadow_receivers_v1"
    )
    depth = read_json(depth_path, DEPTH_RECEIPT_SCHEMA)
    files = {row["base_sample_id"]: row for row in depth["views"]}
    if (
        depth["view_manifest_sha256"] != base["manifest"]["sha256"]
        or len(files) != len(depth["views"])
        or set(files) != {row["base_sample_id"] for row in request["views"]}
    ):
        raise ValueError("A0 depth does not cover the frozen requested IDs")
    checked_path(depth["cameras"])
    result = {}
    for key, row in files.items():
        checked_path(row["alpha"])
        z = np.load(checked_path(row["depth"]), allow_pickle=False)
        points, regions = floor_receivers(z, cameras[key], receiver)
        path = directory / "receivers" / f"{key}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            np.savez(stream, points_nht=points, regions=regions)
        result[key] = reference(path)
    return result


def render_irradiance(
    request: dict[str, Any],
    directory: Path,
    plan: dict[str, Any],
    base: dict[str, Any],
    depth_path: Path,
) -> dict[str, Any]:
    vendor = Path(base["vendor"])
    old = read_json(RUN / "vendor.json", "tennis_s1_vendor_v1")["shadow_v2"]
    new = read_json(checked_path(plan["vendor"]), "tennis_s1_irradiance_vendor_v1")
    if (
        new["base_commit"] != old["fork_commit"]
        or new["wheel_sha256"] != old["wheel_sha256"]
    ):
        raise ValueError("The A2 runtime must reuse the approved shadow-map wheel")
    _, site = verify_shadow_checkout(vendor, old)
    runtime = read_json(checked_path(base["runtime"]), "tennis_s1_runtime_v1")
    _, _, python = verify_runtime(vendor, runtime)
    checkout = vendor / "GS-IR-floor-irradiance"
    verify_checkout(checkout, new["fork_commit"])
    check_native_sources(checkout, old["native_build_commit"], new["fork_commit"])
    receivers = prepare_receivers(request, base, depth_path, directory)
    path = directory / "request.json"
    write_json(path, {**request, "floor_receivers": receivers})
    metrics_path = directory / "metrics.jsonl"
    env = {**vendor_environment(vendor, os.environ), "PYTHONPATH": str(site)}
    subprocess.run(
        [
            python,
            "-B",
            "-m",
            "tennis_s1",
            "--request",
            path,
            "--sha256",
            sha256(path),
            "--metrics",
            metrics_path,
        ],
        cwd=checkout,
        env=env,
        check=True,
    )
    metrics = json.loads(metrics_path.read_bytes())
    expected = {
        f"{row['base_sample_id']}--{row['light_id']}.npz" for row in request["views"]
    }
    source = Path(request["output"])
    if (
        metrics["status"] != "completed"
        or {p.name for p in source.glob("*.npz")} != expected
    ):
        raise ValueError("The A2 irradiance buffers are incomplete")
    receipt = {
        "schema": "tennis_s1_floor_irradiance_render_v1",
        "run_id": os.environ["TENNIS_RUN_ID"],
        "fork_commit": new["fork_commit"],
        "wheel_sha256": old["wheel_sha256"],
        "request": reference(path),
        "metrics": reference(metrics_path),
        "depth": reference(depth_path),
        "receivers": receivers,
        "views": {name: reference(source / name) for name in sorted(expected)},
    }
    write_json(directory / "irradiance-receipt.json", receipt)
    return receipt


def compose(
    root: Path,
    base: dict[str, Any],
    request: dict[str, Any],
    receipt: dict[str, Any],
    *,
    keep_gains: bool,
) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    from frozen_views import IMAGE_SIZE, FrozenViews, decode_jpeg

    manifest = checked_path(base["manifest"])
    frozen = FrozenViews.read(manifest.parent, base["manifest"]["sha256"])
    rows = {row["base_sample_id"]: row for row in frozen.rows(request["split"])}
    records, gains = [], []
    for pair in request["views"]:
        key = pair["base_sample_id"]
        a0 = decode_jpeg(frozen.a0(rows[key])[0], IMAGE_SIZE)
        with (
            np.load(
                checked_path(receipt["receivers"][key]), allow_pickle=False
            ) as inputs,
            np.load(
                checked_path(receipt["views"][f"{key}--{pair['light_id']}.npz"]),
                allow_pickle=False,
            ) as source,
        ):
            image, regions, gain = apply_floor_irradiance(a0, inputs["regions"], source)
        if keep_gains:
            gains.append(gain)
        path = root / "edited" / f"{key}.jpg"
        write_once(path, encode_rgb_jpeg(image))
        counts = np.bincount(regions.ravel(), minlength=len(REGIONS))
        records.append(
            {
                **pair,
                "jpg_sha256": sha256(path),
                "a0_jpeg_sha256": rows[key]["a0_jpeg"]["sha256"],
                "region_counts": dict(zip(REGIONS, counts.tolist(), strict=True)),
                "pixels": int(regions.size),
                "changed_rgb8_pixels": int(np.count_nonzero((a0 != image).any(-1))),
                "gain_percentiles": np.percentile(gain, [5, 50, 95]).tolist()
                if gain.size
                else None,
            }
        )
    return records, gains


def stage(plan_path: Path, plan_sha: str, label: str) -> None:
    if not os.environ.get("TENNIS_RUN_ID"):
        raise RuntimeError(
            "Submit the floor irradiance stage through the shared GPU queue"
        )
    check_file(plan_path, plan_sha)
    plan = read_json(plan_path, SCHEMA)
    if plan["rule"] != RULE:
        raise ValueError("The plan does not identify the A2 rule")
    for ref in [plan["depth_plan"], plan["resource_guard"], *plan["sources"]]:
        checked_path(ref)
    base_path = checked_path(plan["base"])
    base = read_json(base_path, PLAN_SCHEMA)
    modules = [checked_path(ref) for ref in base["qa_modules"]]
    sys.path.insert(0, str(modules[0].parent))
    directory = plan_path.parent / label
    _, template = completed(base_path.parent, "qa", base)
    request = source_request(label, base, template, directory)
    if label == "qa":
        depth_path = calibration_receipt(plan)
    else:
        require_irradiance_qa(plan_path.parent / "qa", plan_sha, plan, base)
        depth_path = render_depth(base, label, directory / "a0-depth")
    receipt = render_irradiance(request, directory, plan, base, depth_path)
    records, gains = compose(
        directory, base, request, receipt, keep_gains=label == "qa"
    )
    if label != "qa":
        write_json(
            directory / "floor-irradiance-shard.json",
            {
                "schema": "tennis_s1_floor_irradiance_shard_v1",
                "plan_sha256": plan_sha,
                "render_receipt_sha256": sha256(directory / "irradiance-receipt.json"),
                "views": records,
            },
        )
        return
    from diagnose_floor_irradiance import compare

    report_path = directory / "geometry-qa.json"
    report = score(
        directory / "edited", base, checked_path(base["anchors"]), report_path
    )
    summary = compare(
        directory, plan, base, base_path.parent, plan_sha, records, gains, report
    )
    print(json.dumps(summary, allow_nan=False), flush=True)
    if report["passed"]:
        validate_score(directory, plan, base, report)
        write_json(
            directory / "qa-pass.json",
            {
                "schema": GATE_SCHEMA,
                "rule": RULE,
                "passed": True,
                "plan_sha256": plan_sha,
                "depth_receipt_sha256": sha256(depth_path),
                "report_sha256": sha256(report_path),
                "irradiance_receipt_sha256": sha256(
                    directory / "irradiance-receipt.json"
                ),
                "diagnosis_sha256": sha256(directory / "diagnosis.json"),
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    make = actions.add_parser("prepare")
    make.add_argument("--plan", required=True, type=Path)
    make.add_argument("--depth-plan", required=True, type=Path)
    make.add_argument("--depth-job", required=True)
    make.add_argument("--a1-plan", required=True, type=Path)
    run = actions.add_parser("stage")
    run.add_argument("--plan", required=True, type=Path)
    run.add_argument("--plan-sha256", required=True)
    run.add_argument("--name", choices=("qa", *RENDER_STAGES), required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args, args.plan.resolve())
    else:
        stage(args.plan.resolve(), args.plan_sha256, args.name)


if __name__ == "__main__":
    main()
