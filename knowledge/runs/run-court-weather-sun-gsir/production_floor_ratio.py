"""Prepare, score and gate the B00 GS-IR floor relighting variant."""

from __future__ import annotations

import argparse
import json
import os
import runpy
import shlex
import sys
from pathlib import Path
from typing import Any

import numpy as np
from diagnose_appearance_qa import score
from make_request import reference, write_json
from production_appearance import (
    PLAN_SCHEMA,
    QA_SCHEMA,
    RECEIPT_SCHEMA,
    REPO,
    checked_path,
    completed,
    render_views,
)
from run_gsir import check_file, check_request, execute, read_json, sha256, write_once
from s1_floor_ratio import (
    EDITED,
    PBR_LUMINANCE_FLOOR,
    REGIONS,
    RULE_NAME,
    compose_linear_ratio,
    floor_depth_regions,
)

from src.utils.data.image_record_store import encode_rgb_jpeg

RUN = Path(__file__).resolve().parent
RATIO_PLAN_SCHEMA = "tennis_s1_floor_ratio_plan_v1"
PASS_SCHEMA = "tennis_s1_floor_ratio_qa_pass_v1"
RENDER_STAGES = ("render-0000", "render-0256", "render-0512", "render-0768")


def source_request(
    label: str, base: dict[str, Any], qa_request: dict[str, Any], directory: Path
) -> dict[str, Any]:
    split, pairs = render_views(label, base)
    # The fork's QA export contains the two linear buffers and their G-buffer.
    return {
        **qa_request,
        "split": split,
        "views": pairs,
        "output": str(directory / "render"),
        "qa": True,
    }


def prepare(base_path: Path, base_sha: str, plan_path: Path) -> None:
    check_file(base_path, base_sha)
    base = read_json(base_path, PLAN_SCHEMA)
    base_root = base_path.parent
    _, qa_request = completed(base_root, "qa", base)
    steps = base["config"]["schedule"]["material_steps"]
    for kind, label, name in (
        ("bake", "bake-join", "ao.pt"),
        ("material", f"material-{steps:05d}", "material.pt"),
    ):
        path = checked_path(qa_request[kind])
        receipt, request = completed(path.parent.parent, label, base)
        if (
            Path(request["output"]).resolve() != path.resolve()
            or receipt["output_files"][name] != qa_request[kind]["sha256"]
        ):
            raise ValueError(
                f"The calibration request is detached from the successful {kind} stage"
            )
    pairs = []
    for label in RENDER_STAGES:
        request = source_request(label, base, qa_request, plan_path.parent / label)
        check_request(request)
        if len(request["views"]) != 256:
            raise ValueError(f"{label}: expected 256 frozen edited views")
        pairs.extend(request["views"])
    if (
        pairs != base["assignments"]["train"]
        or len({row["base_sample_id"] for row in pairs}) != 1024
    ):
        raise ValueError(
            "The job definitions must cover the 1,024 frozen edited IDs exactly once"
        )
    write_json(
        plan_path,
        {
            "schema": RATIO_PLAN_SCHEMA,
            "rule": RULE_NAME,
            "pbr_luminance_floor": PBR_LUMINANCE_FLOOR,
            "source_plan": {"path": str(base_path), "sha256": base_sha},
            "calibration_render_receipt": reference(base_root / "qa" / "receipt.json"),
            "formal_pbr_report": reference(base_root / "qa" / "no-edit-qa.json"),
            "diagnosis": reference(RUN / "appearance-qa-diagnosis.json"),
            "sources": [
                reference(RUN / name)
                for name in (
                    "s1_floor_ratio.py",
                    "production_floor_ratio.py",
                    "diagnose_floor_ratio.py",
                    "diagnose_appearance_qa.py",
                    "make_request.py",
                    "production_appearance.py",
                    "run_gsir.py",
                    "vendor.json",
                )
            ],
            "train_stages": list(RENDER_STAGES),
        },
    )
    plan_sha = sha256(plan_path)
    write_json(
        plan_path.with_name("generation-jobs.json"),
        {
            "schema": "tennis_s1_floor_ratio_generation_jobs_v1",
            "plan_sha256": plan_sha,
            "required_receipt": str(plan_path.parent / "qa" / "qa-pass.json"),
            "jobs": [
                {
                    "name": f"i2710-gsir-floor-ratio-{label}",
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
                            "PYTHONDONTWRITEBYTECODE=1",
                            "OPENBLAS_NUM_THREADS=1",
                            "OMP_NUM_THREADS=1",
                            str(REPO / ".venv/bin/python"),
                            "-B",
                            str(Path(__file__).resolve()),
                            "stage",
                            "--plan",
                            str(plan_path),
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
    print(f"{plan_sha}  {plan_path}")


def open_plan(plan_path: Path, plan_sha: str) -> tuple[dict[str, Any], dict[str, Any]]:
    check_file(plan_path, plan_sha)
    plan = read_json(plan_path, RATIO_PLAN_SCHEMA)
    if (plan["rule"], plan["pbr_luminance_floor"], plan["train_stages"]) != (
        RULE_NAME,
        PBR_LUMINANCE_FLOOR,
        list(RENDER_STAGES),
    ):
        raise ValueError(
            "The plan does not identify the fixed floor ratio and job split"
        )
    for ref in plan["sources"]:
        checked_path(ref)
    base = read_json(checked_path(plan["source_plan"]), PLAN_SCHEMA)
    modules = [checked_path(ref) for ref in base["qa_modules"]]
    sys.path.insert(0, str(modules[0].parent))
    return plan, base


def compose_views(
    source: Path,
    request: dict[str, Any],
    receipt: dict[str, Any],
    base: dict[str, Any],
    output: Path,
    anchors: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    from frozen_views import IMAGE_SIZE, FrozenViews, decode_jpeg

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
    frozen = FrozenViews.read(
        checked_path(base["manifest"]).parent, base["manifest"]["sha256"]
    )
    rows = {row["base_sample_id"]: row for row in frozen.rows(split)}
    by_id = (
        {}
        if anchors is None
        else {row["base_sample_id"]: row["points"] for row in anchors["views"]}
    )
    records = []
    for pair in request["views"]:
        key = pair["base_sample_id"]
        a0_bytes, _ = frozen.a0(rows[key])
        a0 = decode_jpeg(a0_bytes, IMAGE_SIZE)
        relative = f"render/{key}--{pair['light_id']}.npz"
        path = source / relative
        check_file(path, receipt["output_files"][relative])
        with np.load(path, allow_pickle=False) as data:
            support, coverage = data["support"], data["shadow_coverage"]
            floor = floor_depth_regions(
                data["points_nht"], support, coverage, cameras[key], receiver
            )
            image, regions, gain = compose_linear_ratio(
                a0, data["linear"], data["no_edit_pbr"], floor
            )
            points = []
            if by_id:
                visibility = data["shadow_visibility"]
                for point in by_id[key]:
                    if point["a0_xy"] is None:
                        continue
                    x, y = map(round, point["a0_xy"])
                    points.append(
                        {
                            "physical_index": point["physical_index"],
                            "region": REGIONS[regions[y, x]],
                            "sun_visibility": float(visibility[y, x])
                            if (support[y, x] and coverage[y, x])
                            else None,
                            "gain": float(gain[y, x])
                            if regions[y, x] == EDITED
                            else None,
                        }
                    )
        path = output / f"{key}.jpg"
        write_once(path, encode_rgb_jpeg(image))
        counts = np.bincount(regions.ravel(), minlength=len(REGIONS))
        records.append(
            {
                **pair,
                "a0_jpeg_sha256": rows[key]["a0_jpeg"]["sha256"],
                "source_render_sha256": receipt["output_files"][relative],
                "jpg_sha256": sha256(path),
                "pixels": int(regions.size),
                "region_counts": dict(zip(REGIONS, counts.tolist(), strict=True)),
                "unedited_fraction": 1 - int(counts[EDITED]) / regions.size,
                "changed_rgb8_pixels": int(
                    np.count_nonzero((a0 != image).any(axis=-1))
                ),
                "points": points,
            }
        )
    return records


def validate_score(
    directory: Path,
    plan: dict[str, Any],
    base: dict[str, Any],
    report: dict[str, Any],
) -> None:
    formal = read_json(checked_path(plan["formal_pbr_report"]), QA_SCHEMA)
    if (
        report["geometry_rule"] != formal["geometry_rule"]
        or report["thresholds"] != formal["thresholds"]
        or report["vendor_format"] != formal["vendor_format"]
    ):
        raise ValueError(
            "Ratio QA must use the formal geometry rules, thresholds and JPEG format"
        )
    manifest = read_json(
        checked_path(base["manifest"]), "court_weather_sun_view_manifest_v1"
    )
    validator = runpy.run_path(str(checked_path(base["readiness"])))[
        "check_geometry_qa"
    ]
    validator(report, manifest["samples"]["calibration"], base["manifest"]["sha256"])
    for row in report["views"]:
        check_file(
            directory / "edited" / f"{row['base_sample_id']}.jpg", row["vendor_sha256"]
        )


def require_ratio_qa(
    directory: Path, plan: dict[str, Any], base: dict[str, Any], plan_sha: str
) -> None:
    path = directory / "qa-pass.json"
    if not path.is_file():
        raise ValueError(
            "Production rendering requires a passing 32-view floor-ratio QA receipt"
        )
    approval = read_json(path, PASS_SCHEMA)
    if (
        approval["passed"] is not True
        or approval["plan_sha256"] != plan_sha
        or approval["rule"] != RULE_NAME
        or approval["calibration_render_receipt_sha256"]
        != plan["calibration_render_receipt"]["sha256"]
    ):
        raise ValueError("The QA receipt is for a different floor-ratio run")
    checked_path(plan["calibration_render_receipt"])
    report_path = directory / "geometry-qa.json"
    check_file(report_path, approval["report_sha256"])
    check_file(directory / "diagnosis.json", approval["diagnosis_sha256"])
    validate_score(directory, plan, base, read_json(report_path, QA_SCHEMA))


def evaluate_calibration(plan_path: Path, plan_sha: str) -> None:
    from diagnose_floor_ratio import write_diagnosis

    plan, base = open_plan(plan_path, plan_sha)
    base_root = Path(plan["source_plan"]["path"]).parent
    source = checked_path(plan["calibration_render_receipt"]).parent
    receipt, request = completed(base_root, "qa", base)
    if source != base_root / "qa":
        raise ValueError(
            "Calibration receipt must be from the pinned saved-render directory"
        )
    anchor_path = checked_path(base["anchors"])
    anchors = json.loads(anchor_path.read_bytes())
    directory = plan_path.parent / "qa"
    directory.mkdir()
    records = compose_views(
        source, request, receipt, base, directory / "edited", anchors
    )
    report_path = directory / "geometry-qa.json"
    report = score(directory / "edited", base, anchor_path, report_path)
    diagnosis_path = directory / "diagnosis.json"
    diagnosis = write_diagnosis(
        directory, plan, base, plan_sha, records, report, anchors
    )
    print(
        json.dumps(
            {
                key: diagnosis[key]
                for key in ("passed", "geometry", "coverage", "missing_reasons")
            }
        )
    )
    if report["passed"]:
        validate_score(directory, plan, base, report)
        write_json(
            directory / "qa-pass.json",
            {
                "schema": PASS_SCHEMA,
                "rule": RULE_NAME,
                "passed": True,
                "plan_sha256": plan_sha,
                "calibration_render_receipt_sha256": plan["calibration_render_receipt"][
                    "sha256"
                ],
                "report_sha256": sha256(report_path),
                "diagnosis_sha256": sha256(diagnosis_path),
            },
        )


def stage(label: str, plan_path: Path, plan_sha: str) -> None:
    if not os.environ.get("TENNIS_RUN_ID"):
        raise RuntimeError("Submit generation through the shared GPU queue")
    plan, base = open_plan(plan_path, plan_sha)
    require_ratio_qa(plan_path.parent / "qa", plan, base, plan_sha)
    source = checked_path(plan["calibration_render_receipt"]).parent
    _, qa_request = completed(source.parent, "qa", base)
    directory = plan_path.parent / label
    request = source_request(label, base, qa_request, directory)
    request_path = directory / "request.json"
    write_json(request_path, request)
    receipt_path = directory / "receipt.json"
    execute(
        argparse.Namespace(
            request=request_path,
            request_sha256=sha256(request_path),
            vendor=Path(base["vendor"]),
            pin=checked_path(base["runtime"]),
            metrics=directory / "metrics.jsonl",
            receipt=receipt_path,
        )
    )
    receipt = read_json(receipt_path, RECEIPT_SCHEMA)
    records = compose_views(directory, request, receipt, base, directory / "edited")
    write_json(
        directory / "floor-ratio-receipt.json",
        {
            "schema": "tennis_s1_floor_ratio_shard_receipt_v1",
            "rule": RULE_NAME,
            "plan_sha256": plan_sha,
            "render_receipt_sha256": sha256(receipt_path),
            "views": records,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "qa", "stage"):
        command = commands.add_parser(name)
        command.add_argument("--plan", type=Path, required=True)
        if name == "prepare":
            command.add_argument("--source-plan", type=Path, required=True)
            command.add_argument("--source-plan-sha256", required=True)
        else:
            command.add_argument("--plan-sha256", required=True)
        if name == "stage":
            command.add_argument("--name", choices=RENDER_STAGES, required=True)
    args = parser.parse_args()
    plan_path = args.plan.resolve()
    if args.command == "prepare":
        prepare(args.source_plan.resolve(), args.source_plan_sha256, plan_path)
    elif args.command == "qa":
        evaluate_calibration(plan_path, args.plan_sha256)
    else:
        stage(args.name, plan_path, args.plan_sha256)


if __name__ == "__main__":
    main()
