"""Render missing A3 floor samples and define four QA-gated generation jobs."""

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
from make_request import reference, write_json
from production_appearance import PLAN_SCHEMA, QA_SCHEMA, REPO, checked_path, completed
from production_floor_irradiance import SCHEMA as A2_PLAN_SCHEMA
from production_floor_ratio import RENDER_STAGES, source_request, validate_score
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
from s1_floor_apron import REGIONS, floor_geometry, receiver_rows
from s1_floor_irradiance import apply_floor_irradiance
from s1_floor_ratio import EDITED

from src.utils.data.image_record_store import encode_rgb_jpeg

RUN = Path(__file__).resolve().parent
PLAN = "tennis_s1_floor_apron_plan_v1"
RENDER = "tennis_s1_floor_apron_render_v1"
PASS = "tennis_s1_floor_apron_qa_pass_v1"
RULE = "gsir_diffuse_floor_apron_without_depth_v1"
A2_RENDER = "tennis_s1_floor_irradiance_render_v1"
FIELDS = (
    "capture",
    "relit",
    "ambient_coverage",
    "shadow_coverage",
    "shadow_visibility",
)


def prepare(a2_path: Path, a2_sha: str, receipt_sha: str, path: Path) -> None:
    check_file(a2_path, a2_sha)
    a2 = read_json(a2_path, A2_PLAN_SCHEMA)
    receipt_path = a2_path.parent / "qa/irradiance-receipt.json"
    check_file(receipt_path, receipt_sha)
    old_render = read_json(receipt_path, A2_RENDER)
    base_path = checked_path(a2["base"])
    base = read_json(base_path, PLAN_SCHEMA)
    _, template = completed(base_path.parent, "qa", base)
    old_request = read_json(checked_path(old_render["request"]), "tennis_s1_request_v1")
    if {
        k: v for k, v in old_request.items() if k not in ("output", "floor_receivers")
    } != {
        k: v
        for k, v in source_request("qa", base, template, path.parent / "qa").items()
        if k != "output"
    }:
        raise ValueError(
            "A2 and A3 must use identical calibration lighting and scene inputs"
        )
    requests = [
        source_request(label, base, template, path.parent / label)
        for label in RENDER_STAGES
    ]
    for request in requests:
        check_request(request)
    assignments = [row for request in requests for row in request["views"]]
    if (
        any(len(request["views"]) != 256 for request in requests)
        or assignments != base["assignments"]["train"]
        or len({row["base_sample_id"] for row in assignments}) != 1024
    ):
        raise ValueError("A3 generation must cover each of the 1,024 frozen edits once")
    plan = {
        "schema": PLAN,
        "rule": RULE,
        "a2_plan": reference(a2_path),
        "a2_calibration": reference(receipt_path),
        "sources": [
            reference(RUN / name)
            for name in (
                "production_floor_apron.py",
                "s1_floor_apron.py",
                "production_floor_irradiance.py",
                "s1_floor_irradiance.py",
                "s1_floor_ratio.py",
                "production_floor_ratio.py",
                "production_appearance.py",
                "run_gsir.py",
                "diagnose_appearance_qa.py",
                "vendor.json",
            )
        ],
    }
    write_json(path, plan)
    plan_sha = sha256(path)
    write_json(
        path.with_name("generation-jobs.json"),
        {
            "schema": "tennis_s1_floor_apron_generation_jobs_v1",
            "plan_sha256": plan_sha,
            "required_receipt": str(path.parent / "qa/qa-pass.json"),
            "jobs": [
                {
                    "name": f"i2710-gsir-floor-apron-{label}",
                    "resource": "all",
                    "cwd": str(REPO),
                    "edited_views": 256,
                    "command": guarded_command(
                        path, plan_sha, a2["resource_guard"], label
                    ),
                }
                for label in RENDER_STAGES
            ],
        },
    )
    print(f"{plan_sha}  {path}")


def guarded_command(
    path: Path, plan_sha: str, guard: dict[str, str], label: str
) -> str:
    python = str(REPO / ".venv/bin/python")
    return shlex.join(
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
            "900s" if label == "qa" else "3500s",
            "/usr/bin/env",
            f"PYTHONPATH={REPO}",
            "PYTHONDONTWRITEBYTECODE=1",
            "OPENBLAS_NUM_THREADS=1",
            "OMP_NUM_THREADS=1",
            "PATH=/usr/lib/wsl/lib:/usr/bin:/bin",
            python,
            "-B",
            str(checked_path(guard)),
            "--report",
            str(path.parent / label / "resource.json"),
            "--",
            python,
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
    )


def open_plan(path: Path, plan_sha: str) -> tuple[dict[str, Any], dict[str, Any], Path]:
    check_file(path, plan_sha)
    plan = read_json(path, PLAN)
    if plan["rule"] != RULE:
        raise ValueError("The plan must specify the fixed A3 rule")
    for ref in plan["sources"]:
        checked_path(ref)
    a2 = read_json(checked_path(plan["a2_plan"]), A2_PLAN_SCHEMA)
    checked_path(a2["resource_guard"])
    base_path = checked_path(a2["base"])
    base = read_json(base_path, PLAN_SCHEMA)
    qa_modules = [checked_path(ref) for ref in base["qa_modules"]]
    sys.path.insert(0, str(qa_modules[0].parent))
    return plan, base, base_path


def qa_search_pixels(a0_linear: np.ndarray, anchor: dict, settings: Any) -> np.ndarray:
    from geometry_qa import SEARCH_PX, prepare_intersection

    covered = np.zeros(a0_linear.shape, dtype=bool)
    for point in anchor["points"]:
        if point["a0_xy"] is None:
            continue
        template, reason = prepare_intersection(a0_linear, point, settings)
        if template is None:
            raise ValueError(f"Frozen stripe template changed: {reason}")
        x0, y0, x1, y1 = template.bounds
        r = SEARCH_PX
        covered[y0 - r : y1 + r, x0 - r : x1 + r] = True
    return covered


def prepare_receivers(
    request: dict[str, Any],
    base: dict[str, Any],
    directory: Path,
    old_render: dict[str, Any] | None,
) -> dict[str, dict[str, str]]:
    from frozen_views import IMAGE_SIZE, FrozenViews
    from qa_anchors import LUMINANCE, FitSettings
    from qa_metrics import linear_rgb

    scene, _ = check_request(request)
    split = request["split"]
    name = f"cameras/{split}.json"
    camera_path = Path(base["config"]["scene"]) / name
    check_file(camera_path, scene["files"][name])
    cameras = {
        row["base_sample_id"]: row
        for row in read_json(camera_path, "court_weather_sun_cameras_v1")["cameras"]
    }
    receiver = read_json(
        checked_path(base["shadow"]["receiver_plan"]), "tennis_s1_shadow_receivers_v1"
    )
    manifest = checked_path(base["manifest"])
    frozen = FrozenViews.read(manifest.parent, base["manifest"]["sha256"])
    if (
        receiver["weather_box"]["reference_court"]
        != frozen.document["target_court"]["binding"]["court_instance_id"]
    ):
        raise ValueError(
            "The floor, net and apron must belong to the frozen target court"
        )
    rows = {row["base_sample_id"]: row for row in frozen.rows(split)}
    if old_render is not None:
        doc = json.loads(checked_path(base["anchors"]).read_bytes())
        anchors = {row["base_sample_id"]: row for row in doc["views"]}
        settings = FitSettings(**doc["fit_settings"])
    refs = {}
    for pair in request["views"]:
        key = pair["base_sample_id"]
        xy, areas, tags = floor_geometry(cameras[key], receiver)
        selected = tags == EDITED
        if old_render is None:
            samples = receiver_rows(xy, selected, receiver)
        else:
            a0 = linear_rgb(frozen.a0(rows[key])[0], IMAGE_SIZE) @ LUMINANCE
            search = qa_search_pixels(a0, anchors[key], settings)
            selected |= search & (areas > 0)
            with np.load(
                checked_path(old_render["receivers"][key]), allow_pickle=False
            ) as old:
                samples = receiver_rows(xy, selected, receiver, a2=old)
        path = directory / "receivers" / f"{key}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            np.savez(stream, regions=tags, areas=areas, **samples)
        refs[key] = reference(path)
    return refs


def vendor_invocation(
    plan: dict[str, Any], base: dict[str, Any]
) -> tuple[Path, Path, dict]:
    a2 = read_json(checked_path(plan["a2_plan"]), A2_PLAN_SCHEMA)
    previous = read_json(RUN / "vendor.json", "tennis_s1_vendor_v1")["shadow_v2"]
    pin = read_json(checked_path(a2["vendor"]), "tennis_s1_irradiance_vendor_v1")
    if (pin["base_commit"], pin["wheel_sha256"]) != (
        previous["fork_commit"],
        previous["wheel_sha256"],
    ):
        raise ValueError("A3 must use the existing A2 irradiance runtime")
    vendor = Path(base["vendor"])
    _, site = verify_shadow_checkout(vendor, previous)
    runtime = read_json(checked_path(base["runtime"]), "tennis_s1_runtime_v1")
    _, _, python = verify_runtime(vendor, runtime)
    checkout = vendor / "GS-IR-floor-irradiance"
    verify_checkout(checkout, pin["fork_commit"])
    check_native_sources(checkout, previous["native_build_commit"], pin["fork_commit"])
    return (
        checkout,
        Path(python),
        {
            **pin,
            "environment": {
                **vendor_environment(vendor, os.environ),
                "PYTHONPATH": str(site),
            },
        },
    )


def render(
    directory: Path,
    plan: dict[str, Any],
    base: dict[str, Any],
    request: dict[str, Any],
    old_render: dict[str, Any] | None,
) -> dict[str, Any]:
    checkout, python, runtime = vendor_invocation(plan, base)
    if old_render is not None and any(
        runtime[key] != old_render[key] for key in ("fork_commit", "wheel_sha256")
    ):
        raise ValueError(
            "A3 must use the runtime that computed the saved A2 illuminations"
        )
    receivers = prepare_receivers(request, base, directory, old_render)
    request_path, metrics_path = directory / "request.json", directory / "metrics.jsonl"
    write_json(request_path, {**request, "floor_receivers": receivers})
    subprocess.run(
        [
            python,
            "-B",
            "-m",
            "tennis_s1",
            "--request",
            request_path,
            "--sha256",
            sha256(request_path),
            "--metrics",
            metrics_path,
        ],
        cwd=checkout,
        env=runtime["environment"],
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
        raise ValueError("The A3 irradiance buffers are incomplete")
    result = {
        "schema": RENDER,
        "run_id": os.environ["TENNIS_RUN_ID"],
        "fork_commit": runtime["fork_commit"],
        "wheel_sha256": runtime["wheel_sha256"],
        "request": reference(request_path),
        "metrics": reference(metrics_path),
        "a2_calibration": None if old_render is None else plan["a2_calibration"],
        "receivers": receivers,
        "views": {name: reference(source / name) for name in sorted(expected)},
    }
    write_json(directory / "irradiance-receipt.json", result)
    return result


def merge_samples(a2_row: np.ndarray, new: Any, old: Any) -> dict[str, np.ndarray]:
    from_old = a2_row >= 0
    merged = {}
    for name in FIELDS:
        values = new[name]
        if len(values) != np.count_nonzero(~from_old):
            raise ValueError(f"Invalid number of newly evaluated {name} samples")
        destination = np.empty((len(a2_row), *values.shape[1:]), values.dtype)
        destination[~from_old] = values
        if old is not None:
            destination[from_old] = old[name][a2_row[from_old]]
        elif from_old.any():
            raise ValueError("Saved A2 irradiance is missing")
        merged[name] = destination
    return merged


def views(directory: Path, base: dict, receipt: dict):
    from frozen_views import IMAGE_SIZE, FrozenViews, decode_jpeg

    request = read_json(checked_path(receipt["request"]), "tennis_s1_request_v1")
    manifest = checked_path(base["manifest"])
    frozen = FrozenViews.read(manifest.parent, base["manifest"]["sha256"])
    rows = {row["base_sample_id"]: row for row in frozen.rows(request["split"])}
    old = (
        None
        if receipt["a2_calibration"] is None
        else read_json(checked_path(receipt["a2_calibration"]), A2_RENDER)
    )
    for pair in request["views"]:
        key = pair["base_sample_id"]
        name = f"{key}--{pair['light_id']}.npz"
        a0 = decode_jpeg(frozen.a0(rows[key])[0], IMAGE_SIZE)
        with (
            np.load(
                checked_path(receipt["receivers"][key]), allow_pickle=False
            ) as inputs,
            np.load(checked_path(receipt["views"][name]), allow_pickle=False) as new,
        ):
            if old is None:
                samples = merge_samples(inputs["a2_row"], new, None)
            else:
                with np.load(
                    checked_path(old["views"][name]), allow_pickle=False
                ) as prior:
                    samples = merge_samples(inputs["a2_row"], new, prior)
            tags, areas = inputs["regions"], inputs["areas"]
            indices = inputs["indices"]
            in_edit = tags.ravel()[indices] == EDITED
            if not np.array_equal(indices[in_edit], np.flatnonzero(tags == EDITED)):
                raise ValueError("The irradiance rows do not cover the A3 editing mask")
            edited, reasons, gains = apply_floor_irradiance(
                a0, tags, {field: values[in_edit] for field, values in samples.items()}
            )
        if not np.array_equal(a0[reasons != EDITED], edited[reasons != EDITED]):
            raise ValueError(
                "A3 must leave excluded RGB8 unchanged before JPEG encoding"
            )
        jpg = directory / "edited" / f"{key}.jpg"
        payload = encode_rgb_jpeg(edited)
        if jpg.exists():
            if jpg.read_bytes() != payload:
                raise ValueError(f"Existing edited JPEG differs for {key}")
        else:
            write_once(jpg, payload)
        counts = np.bincount(reasons.ravel(), minlength=len(REGIONS))
        record = {
            **pair,
            "jpg_sha256": sha256(jpg),
            "a0_jpeg_sha256": rows[key]["a0_jpeg"]["sha256"],
            "region_counts": dict(zip(REGIONS, counts.tolist(), strict=True)),
        }
        yield record, a0, reasons, areas, gains, indices, samples


def require_qa(
    qa: Path, plan_sha: str, plan: dict[str, Any], base: dict[str, Any]
) -> None:
    path = qa / "qa-pass.json"
    if not path.is_file():
        raise ValueError("Generation requires a passing A3 32-view QA receipt")
    gate = read_json(path, PASS)
    if (gate["passed"], gate["rule"], gate["plan_sha256"]) != (True, RULE, plan_sha):
        raise ValueError("QA receipt does not approve this A3 plan")
    check_file(qa / "irradiance-receipt.json", gate["irradiance_receipt_sha256"])
    report_path = qa / "geometry-qa.json"
    check_file(report_path, gate["report_sha256"])
    prior = read_json(checked_path(plan["a2_plan"]), A2_PLAN_SCHEMA)
    validate_score(qa, prior, base, read_json(report_path, QA_SCHEMA))


def stage(path: Path, plan_sha: str, label: str) -> None:
    if not os.environ.get("TENNIS_RUN_ID"):
        raise RuntimeError("Submit A3 illumination through the shared GPU queue")
    plan, base, base_path = open_plan(path, plan_sha)
    directory = path.parent / label
    if label != "qa":
        require_qa(path.parent / "qa", plan_sha, plan, base)
    _, template = completed(base_path.parent, "qa", base)
    request = source_request(label, base, template, directory)
    previous = (
        read_json(checked_path(plan["a2_calibration"]), A2_RENDER)
        if label == "qa"
        else None
    )
    receipt = render(directory, plan, base, request, previous)
    if label != "qa":
        records = [record for record, *_ in views(directory, base, receipt)]
        write_json(
            directory / "floor-apron-shard.json",
            {
                "schema": "tennis_s1_floor_apron_shard_v1",
                "plan_sha256": plan_sha,
                "render_receipt_sha256": sha256(directory / "irradiance-receipt.json"),
                "views": records,
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    make = subcommands.add_parser("prepare")
    make.add_argument("--a2-plan", required=True, type=Path)
    make.add_argument("--a2-plan-sha256", required=True)
    make.add_argument("--a2-receipt-sha256", required=True)
    make.add_argument("--plan", required=True, type=Path)
    for action in ("stage", "command"):
        sub = subcommands.add_parser(action)
        sub.add_argument("--plan", required=True, type=Path)
        sub.add_argument("--plan-sha256", required=True)
        sub.add_argument("--name", choices=("qa", *RENDER_STAGES), required=True)
    args = parser.parse_args()
    path = args.plan.resolve()
    if args.action == "prepare":
        prepare(
            args.a2_plan.resolve(), args.a2_plan_sha256, args.a2_receipt_sha256, path
        )
    elif args.action == "command":
        plan, _, _ = open_plan(path, args.plan_sha256)
        a2 = read_json(checked_path(plan["a2_plan"]), A2_PLAN_SCHEMA)
        print(guarded_command(path, args.plan_sha256, a2["resource_guard"], args.name))
    else:
        stage(path, args.plan_sha256, args.name)


if __name__ == "__main__":
    main()
