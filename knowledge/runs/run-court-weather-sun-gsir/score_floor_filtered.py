"""Score A4 with the existing stripe anchors and compare the sixteen A3 misses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from check_floor_filtered_shadows import open_gate_plan
from diagnose_appearance_qa import score
from diagnose_floor_apron import (
    SUMMARY,
    boundary_context,
    counts,
    floor_visibility,
    stripe_window,
)
from make_request import write_json
from production_appearance import QA_SCHEMA, checked_path
from production_floor_apron import A2_PLAN_SCHEMA, RENDER, views
from production_floor_filtered import PASS, RUN, open_render_plan, require_direct
from production_floor_ratio import validate_score
from run_gsir import check_file, read_json, sha256
from s1_floor_ratio import EDITED
from summarize_stripe_shadows import counts as caster_counts
from summarize_stripe_shadows import draw_missing, indices_for, load_trace
from trace_stripe_shadows import PLAN as TRACE_PLAN
from trace_stripe_shadows import RECEIPT as TRACE_RECEIPT
from trace_stripe_shadows import boundary_pixels


def missing_crops(plan: dict, report: dict, directory: Path, base: dict) -> Path:
    traces = read_json(checked_path(plan["stripe_plan"]), TRACE_PLAN)
    receipt = read_json(checked_path(plan["stripe_receipt"]), TRACE_RECEIPT)
    if receipt["plan_sha256"] != plan["stripe_plan"]["sha256"]:
        raise ValueError("The A3 traces must correspond to the scored intersections")
    a3 = read_json(checked_path(traces["qa_report"]), QA_SCHEMA)
    crops = []
    for row in traces["views"]:
        missing = [point for point in row["points"] if point["missing"]]
        if row["method"] != "a3" or not missing:
            continue
        key = row["base_sample_id"]
        data = load_trace(
            checked_path(row["probe"]),
            checked_path(receipt["outputs"][f"a3--{key}.npz"]),
        )
        for point in missing:
            index = point["view_index"] - 1
            old, new = a3["views"][index], report["views"][index]
            measured = new["points"][point["physical_index"]]
            if {old["base_sample_id"], new["base_sample_id"]} != {key} or measured[
                "a0_xy"
            ] != point["a0_xy"]:
                raise ValueError("The crop must use the same camera and A0 anchor")
            positions = indices_for(
                data["pixels"], np.asarray(point["pixels"], dtype=np.int64)
            )
            crops.append(
                {
                    **point,
                    "base_sample_id": key,
                    "pixels": data["pixels"][positions],
                    "class": data["class"][positions],
                    "a3_sha256": old["vendor_sha256"],
                    "a4_sha256": new["vendor_sha256"],
                    "a4_missing": measured["vendor_xy"] is None,
                }
            )
    crops.sort(key=lambda row: (row["view_index"], row["physical_index"]))
    return draw_missing(crops, directory, base, traces, a4_jpegs=directory / "edited")


def analyze(path: Path, plan_sha: str, receipt_sha: str) -> None:
    plan, _ = open_render_plan(path, plan_sha)
    gate_path = checked_path(plan["gate_plan"])
    _, a3, base, pin = open_gate_plan(gate_path, plan["gate_plan"]["sha256"])
    direct = require_direct(plan, pin)
    from composite import srgb_to_linear
    from qa_anchors import LUMINANCE, FitSettings

    directory = path.parent / "qa"
    receipt_path = directory / "irradiance-receipt.json"
    check_file(receipt_path, receipt_sha)
    receipt = read_json(receipt_path, RENDER)
    if (
        receipt["plan_sha256"],
        receipt["direct_receipt"],
        receipt["fork_commit"],
        receipt["wheel_sha256"],
    ) != (plan_sha, direct, pin["fork_commit"], pin["wheel_sha256"]):
        raise ValueError(
            "A4 must be scored with the matching direct-light and rendering receipts"
        )
    prior = read_json(RUN / "floor-apron-qa-evidence.json", SUMMARY)
    anchors_path = checked_path(base["anchors"])
    doc = json.loads(anchors_path.read_bytes())
    settings = FitSettings(**doc["fit_settings"])
    anchors = {row["base_sample_id"]: row for row in doc["views"]}
    areas = {name: {"pixels": 0, "edited": 0} for name in ("play", "apron")}
    observations, gains = {}, []
    for record, a0, reasons, area, gain, indices, samples in views(
        directory, base, receipt
    ):
        key = record["base_sample_id"]
        mask = reasons == EDITED
        for i, total in enumerate(areas.values(), start=1):
            selected = area == i
            total["pixels"] += int(selected.sum())
            total["edited"] += int((selected & mask).sum())
        gains.append(gain)
        light = record["light_id"]
        with np.load(
            checked_path(receipt["views"][f"{key}--{light}.npz"]), allow_pickle=False
        ) as data:
            labels = data["shadow_caster_class"]
            shadowed = samples["shadow_coverage"] & (samples["shadow_visibility"] < 0.5)
            if not np.array_equal(labels > 0, shadowed) or (labels > 3).any():
                raise ValueError(
                    "The A4 shadow samples must have real v2 caster labels"
                )
        classes = np.zeros_like(mask, dtype=np.uint8)
        classes.ravel()[indices] = labels
        visibility = floor_visibility(mask.shape, indices, samples)
        a0_luma = srgb_to_linear(a0.astype(np.float32) / 255) @ LUMINANCE
        for point in anchors[key]["points"]:
            if point["a0_xy"] is None:
                continue
            box, cores = stripe_window(a0_luma, point, settings)
            endpoints = boundary_pixels(visibility[box], cores)
            observations[key, point["physical_index"]] = {
                **boundary_context(a0_luma, point, settings, mask, visibility),
                "caster_counts": caster_counts(classes[box][endpoints]),
            }
    report_path = directory / "geometry-qa.json"
    report = score(directory / "edited", base, anchors_path, report_path)
    if (
        report["geometry_rule"] != prior["geometry_rule"]
        or report["thresholds"] != prior["thresholds"]
        or report["anchors_sha256"] != prior["inputs"]["anchors"]
        or len(observations) != report["geometry"]["a0_anchors"]
    ):
        raise ValueError("A4 must use the frozen A0 anchors and unchanged QA")
    missing = []
    for row in report["views"]:
        key = row["base_sample_id"]
        for point in row["points"]:
            if point["a0_xy"] is not None and point["vendor_xy"] is None:
                missing.append(
                    {
                        **point,
                        "base_sample_id": key,
                        **observations[key, point["physical_index"]],
                    }
                )
    figure = missing_crops(plan, report, directory, base)
    gain = np.concatenate(gains)
    result: dict[str, Any] = {
        "schema": "tennis_s1_floor_filtered_qa_v1",
        "plan_sha256": plan_sha,
        "irradiance_receipt_sha256": receipt_sha,
        "report_sha256": sha256(report_path),
        "geometry_rule": report["geometry_rule"],
        "thresholds": report["thresholds"],
        "direct_receipt": direct,
        "figure": {"file": figure.name, "sha256": sha256(figure)},
        "methods": {
            **{name: prior["methods"][name] for name in ("a1", "a3")},
            "a4": {
                "passed": report["passed"],
                "geometry": report["geometry"],
                "areas": areas,
                "gain_p5_p50_p95": np.percentile(gain, [5, 50, 95]).tolist()
                if gain.size
                else None,
                "missing_boundary_counts": counts(missing),
                "missing_boundaries": missing,
            },
        },
    }
    write_json(directory / "a4-comparison.json", result)
    if report["passed"]:
        a2 = read_json(checked_path(a3["a2_plan"]), A2_PLAN_SCHEMA)
        validate_score(directory, a2, base, report)
        write_json(
            Path(plan["qa_receipt"]),
            {
                "schema": PASS,
                "passed": True,
                "plan_sha256": plan_sha,
                "direct_receipt": direct,
                "irradiance_receipt_sha256": receipt_sha,
                "report_sha256": sha256(report_path),
            },
        )
    print(
        json.dumps(
            {"a4": result["methods"]["a4"], "report": result["report_sha256"]},
            ensure_ascii=False,
        )
    )


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--irradiance-receipt-sha256", required=True)
    args = cli.parse_args()
    analyze(args.plan.resolve(), args.plan_sha256, args.irradiance_receipt_sha256)


if __name__ == "__main__":
    main()
