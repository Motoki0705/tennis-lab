"""Compare the existing B00 QA renders under the common rules, on CPU."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from make_request import write_json
from production_appearance import PLAN_SCHEMA, QA_SCHEMA, checked_path, completed
from run_gsir import check_file, read_json, sha256

KINDS = ("a0", "sh", "pbr", "relit")
LABELS = ("A0 / NHT", "S1 / SH", "S1 / PBR", "S1 / relit")
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
EDGE_FRACTION = 0.05
GAIN_SIGMA_PX = 3.0
GAIN_OFFSET = 0.02
GAIN_LIMITS = (0.25, 4.0)


def display_luminance(rgb: np.ndarray, exposure: float) -> np.ndarray:
    exposed = rgb.astype(np.float32) * exposure
    toned = exposed / (1 + (exposed @ LUMA)[..., None])
    return np.clip(toned, 0, 1) @ LUMA


def relighting_gain(
    relit: np.ndarray, pbr: np.ndarray, covered: np.ndarray, exposure: float,
) -> np.ndarray:
    """Estimate a smooth display-linear luminance ratio for a diagnostic only."""
    numerator = display_luminance(relit, exposure) + GAIN_OFFSET
    denominator = display_luminance(pbr, exposure) + GAIN_OFFSET
    log_gain = np.log(np.clip(numerator / denominator, *GAIN_LIMITS))
    weight = cv2.GaussianBlur(covered.astype(np.float32), (0, 0), GAIN_SIGMA_PX)
    weighted = cv2.GaussianBlur(np.where(covered, log_gain, 0), (0, 0), GAIN_SIGMA_PX)
    return np.exp(np.where(covered, weighted / np.maximum(weight, 1e-6), 0))


def inventory(folder: Path, plan: dict[str, Any], output: Path) -> dict[str, Path]:
    """Check the exact byte inventory and give the QA script its expected filenames."""
    from frozen_views import FrozenViews

    receipt, _ = completed(folder, "qa", plan)
    manifest = checked_path(plan["manifest"])
    views = FrozenViews.read(manifest.parent, plan["manifest"]["sha256"])
    light_by_id = {row["base_sample_id"]: row["light_id"] for row in plan["assignments"]["calibration"]}
    dirs = {kind: output / kind for kind in KINDS}
    for directory in dirs.values():
        directory.mkdir()
    arrays = {}
    for row in views.calibration():
        key = row["base_sample_id"]
        (dirs["a0"] / f"{key}.jpg").write_bytes(views.a0(row)[0])
        stem = f"{key}--{light_by_id[key]}"
        for kind, suffix in (("sh", "--no-edit-sh"), ("pbr", "--no-edit-pbr"), ("relit", "")):
            name = f"{stem}{suffix}.jpg"
            image = folder / "qa" / "jpeg" / name
            check_file(image, receipt["jpeg_publication"][name])
            (dirs[kind] / f"{key}.jpg").hardlink_to(image)
        name = f"render/{stem}.npz"
        arrays[key] = folder / "qa" / name
        check_file(arrays[key], receipt["output_files"][name])
    return arrays


def score(folder: Path, plan: dict[str, Any], anchors: Path, output: Path) -> dict[str, Any]:
    from frozen_views import FrozenViews
    from qa_metrics import evaluate

    manifest = Path(plan["manifest"]["path"])
    views = FrozenViews.read(manifest.parent, plan["manifest"]["sha256"])
    result = evaluate(
        views, anchors, folder, vendor_format="jpeg", max_p95_px=2.0, max_missing=None,
        black_level=0.0001, patches=["court-000", "court-001", "line_core"],
    )
    write_json(output, result)
    return result


def outcome(points: dict[str, dict[str, Any]]) -> str | None:
    return next((kind for kind in KINDS[1:] if points[kind]["vendor_xy"] is None), None)


def classify(
    plan: dict[str, Any], anchors: dict[str, Any], reports: dict[str, dict[str, Any]], arrays: dict[str, Path],
) -> tuple[list[dict[str, Any]], float]:
    """Use the frozen A0 anchors to measure depth and border independently of matching."""
    manifest = read_json(Path(plan["manifest"]["path"]), "court_weather_sun_view_manifest_v1")
    spots = []
    rows = manifest["samples"]["calibration"]
    for i, (row, anchor) in enumerate(zip(rows, anchors["views"], strict=True)):
        key = row["base_sample_id"]
        views = {kind: report["views"][i] for kind, report in reports.items()}
        if key != anchor["base_sample_id"] or any(
            view["base_sample_id"] != key or view["a0_jpeg_sha256"] != row["a0_jpeg"]["sha256"]
            for view in views.values()
        ):
            raise ValueError("QA reports must use the same ordered calibration IDs and A0 bytes")
        projection = {
            point["physical_index"]: point for cls in row["target_projection"]["classes"] for point in cls["points"]
        }
        width, height = row["camera"]["width"], row["camera"]["height"]
        with np.load(arrays[key], allow_pickle=False) as source:
            support = source["shadow_coverage"] & source["support"]
            visibility = source["shadow_visibility"]
        for point in anchor["points"]:
            if point["a0_xy"] is None:
                continue
            index = point["physical_index"]
            points = {kind: view["points"][index] for kind, view in views.items()}
            if any(p["physical_index"] != index or p["a0_xy"] != point["a0_xy"] for p in points.values()):
                raise ValueError("Report and frozen physical intersection differ")
            x, y = point["a0_xy"]
            col, pixel_row = round(x), round(y)
            if not (0 <= col < width and 0 <= pixel_row < height):
                raise ValueError("An A0 anchor is outside the native raster")
            vis = float(visibility[pixel_row, col]) if support[pixel_row, col] else None
            border = min(x, y, width - 1 - x, height - 1 - y)
            spots.append({
                "view_index": i + 1, "base_sample_id": key, "physical_index": index,
                "physical_name": point["physical_name"], "a0_xy": [x, y],
                "camera_depth_m": projection[index]["camera_depth_m"], "image_border_native_px": border,
                "near_edge": border <= EDGE_FRACTION * min(width, height), "relit_sun_visibility": vis,
                "shadow": None if vis is None else vis < 0.5, "first_missing": outcome(points),
                "measurement": {kind: {k: p[k] for k in ("vendor_xy", "displacement_px512", "reason")}
                                for kind, p in points.items()},
            })
    far_cutoff = float(np.quantile([spot["camera_depth_m"] for spot in spots], 0.75))
    for spot in spots:
        spot["far"] = spot["camera_depth_m"] >= far_cutoff
    return spots, far_cutoff


def estimate(
    output: Path, plan: dict[str, Any], arrays: dict[str, Path], anchors: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from composite import linear_to_srgb, srgb_to_linear
    from frozen_views import IMAGE_SIZE, decode_jpeg

    from src.utils.data.image_record_store import encode_rgb_jpeg

    light_root = Path(plan["config"]["light_root"])
    lighting = light_root / "lighting-manifest.json"
    check_file(lighting, plan["config"]["lighting_sha256"])
    exposure = float(read_json(lighting, "court_weather_sun_lighting_v1")["exposure"])
    target = output / "ratio"
    target.mkdir()
    coverage = []
    for key, path in arrays.items():
        unit = decode_jpeg((output / "a0" / f"{key}.jpg").read_bytes(), IMAGE_SIZE).astype(np.float32) / 255
        with np.load(path, allow_pickle=False) as source:
            support = source["support"] & source["shadow_coverage"]
            gain = relighting_gain(source["linear"], source["no_edit_pbr"], support, exposure)
        linear = srgb_to_linear(unit) * gain[..., None]
        display = linear_to_srgb(np.clip(linear, 0, 1))
        jpeg = encode_rgb_jpeg(np.rint(np.clip(display, 0, 1) * 255).astype(np.uint8), quality=95)
        (target / f"{key}.jpg").write_bytes(jpeg)
        coverage.append({
            "base_sample_id": key, "supported_pixel_fraction": float(support.mean()),
            "gain_p05_p50_p95": np.quantile(gain[support], [0.05, 0.5, 0.95]).tolist(),
            "gain_clipping_pixel_fraction": float(((linear > 1).any(axis=-1) & support).mean()),
        })
    result = score(target, plan, anchors, output / "ratio-qa.json")
    return result, {"offset": GAIN_OFFSET, "gain_limits": GAIN_LIMITS, "log_gain_sigma_native_px": GAIN_SIGMA_PX,
                    "exposure": exposure, "views": coverage}


def summarize(
    spots: list[dict[str, Any]], reports: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    summary = {}
    for kind, report in reports.items():
        missing = Counter(
            spot["measurement"][kind]["reason"] for spot in spots if spot["measurement"][kind]["vendor_xy"] is None
        )
        if sum(missing.values()) != report["geometry"]["vendor_missing"]:
            raise ValueError("Report and per-anchor missing counts differ")
        summary[kind] = {"passed": report["passed"], "checks": report["checks"], "geometry": report["geometry"],
                         "vendor_missing_reasons": dict(missing)}
    by_view = [
        {"view_index": i + 1, "base_sample_id": row["base_sample_id"], "a0_anchors": row["geometry"]["a0_anchors"],
         "missing": {kind: report["views"][i]["geometry"]["vendor_missing"] for kind, report in reports.items()}}
        for i, row in enumerate(reports["a0"]["views"])
    ]
    contexts = {}
    for stage in ("all", *KINDS[1:], "present_in_all"):
        subset = [s for s in spots if stage == "all" or (s["first_missing"] or "present_in_all") == stage]
        contexts[stage] = {
            "anchors": len(subset), "shadow": sum(s["shadow"] is True for s in subset),
            "sun_visible": sum(s["shadow"] is False for s in subset),
            "uncovered": sum(s["shadow"] is None for s in subset),
            "far": sum(s["far"] for s in subset), "near_edge": sum(s["near_edge"] for s in subset),
        }
    return summary, by_view, contexts


def figures(spots: list[dict[str, Any]], output: Path) -> list[dict[str, Any]]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    missing = [spot for spot in spots if spot["first_missing"] is not None]
    counts = Counter(spot["view_index"] for spot in missing)
    selected = sorted(counts, key=lambda index: (-counts[index], index))[:3]
    rows = []
    for view_index in selected:
        candidates = [s for s in missing if s["view_index"] == view_index]
        chosen = []
        for kind in KINDS[1:]:
            match = next((s for s in candidates if s["first_missing"] == kind), None)
            if match is not None:
                chosen.append(match)
        chosen = (chosen + [s for s in candidates if s not in chosen])[:3]
        key = chosen[0]["base_sample_id"]
        images = []
        for kind in KINDS:
            with Image.open(output / kind / f"{key}.jpg") as image:
                images.append(np.asarray(image.convert("RGB")))
        figure, axes = plt.subplots(len(chosen), 4, squeeze=False, figsize=(9, 2.15 * len(chosen) + 0.4))
        figure.suptitle(f"B00 calibration view {view_index:02d} · {key[:12]} · {counts[view_index]} affected intersections")
        for spot, panels in zip(chosen, axes, strict=True):
            x, y = spot["a0_xy"]
            left, top = max(0, round(x) - 34), max(0, round(y) - 34)
            right, bottom = min(images[0].shape[1], round(x) + 35), min(images[0].shape[0], round(y) + 35)
            for kind, label, ax, image in zip(KINDS, LABELS, panels, images, strict=True):
                ax.imshow(image[top:bottom, left:right])
                ax.plot(x - left, y - top, "+", color="#37e3f3", ms=10, mew=1.2)
                point = spot["measurement"][kind]["vendor_xy"]
                if point is not None and kind != "a0":
                    ax.plot(point[0] - left, point[1] - top, marker="o", mfc="none", mec="#ffe07c", ms=9)
                ax.set_xlim(-0.5, right - left - 0.5)
                ax.set_ylim(bottom - top - 0.5, -0.5)
                status = "missing" if point is None else "matched"
                if kind == "a0":
                    status = spot["physical_name"].replace("_", " ")
                ax.set_title(f"{label} · {status}", fontsize=8, color="#9d281c" if point is None else "#263238")
                ax.set_axis_off()
        figure.tight_layout()
        path = output / f"qa-missing-view-{view_index:02d}.png"
        figure.savefig(path, dpi=145)
        plt.close(figure)
        rows.append({"view_index": view_index, "base_sample_id": key, "misses_in_any": counts[view_index],
                     "physical_indices": [s["physical_index"] for s in chosen], "file": path.name, "sha256": sha256(path)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    check_file(args.plan, args.plan_sha256)
    plan = read_json(args.plan, PLAN_SCHEMA)
    qa_source, *_ = [checked_path(ref) for ref in plan["qa_modules"]]

    sys.path.insert(0, str(qa_source.parent))
    anchor_path = checked_path(plan["anchors"])
    anchor_file = read_json(anchor_path, "court_weather_sun_qa_anchors_v1")
    args.output.mkdir(parents=True)
    arrays = inventory(args.plan.parent, plan, args.output)
    formal = args.plan.parent / "qa/no-edit-qa.json"
    formal_evidence = read_json(Path(__file__).with_name("appearance-qa-evidence.json"),
                                "tennis_s1_appearance_qa_evidence_v1")
    if formal_evidence["plan_sha256"] != args.plan_sha256:
        raise ValueError("The diagnosis requires the recorded formal S1 QA attempt")
    check_file(formal, formal_evidence["report_sha256"])
    reports = {}
    for kind in KINDS:
        if kind == "pbr":
            report = read_json(formal, QA_SCHEMA)
            for view in report["views"]:
                check_file(args.output / "pbr" / f"{view['base_sample_id']}.jpg", view["vendor_sha256"])
        else:
            report = score(args.output / kind, plan, anchor_path, args.output / f"{kind}-qa.json")
        reports[kind] = report
        print(kind, report["geometry"]["vendor_missing"], report["geometry"]["p95_px512"], flush=True)
    if not reports["a0"]["passed"] or reports["a0"]["geometry"]["vendor_missing"] != 0:
        raise ValueError("A0 needs the complete common QA reference")
    ratio_settings = None
    if reports["sh"]["geometry"]["vendor_missing"] > reports["sh"]["thresholds"]["max_vendor_missing"]:
        reports["ratio"], ratio_settings = estimate(args.output, plan, arrays, anchor_path)
    if any(
        report["geometry_rule"] != reports["pbr"]["geometry_rule"]
        or report["thresholds"] != reports["pbr"]["thresholds"]
        or report["anchors_sha256"] != plan["anchors"]["sha256"]
        or report["view_manifest_sha256"] != plan["manifest"]["sha256"]
        for report in reports.values()
    ):
        raise ValueError("All measurements must use the existing formal QA rule and inputs")
    spots, far_cutoff = classify(plan, anchor_file, reports, arrays)
    summary, by_view, contexts = summarize(spots, reports)
    evidence = {
        "schema": "tennis_s1_qa_diagnosis_v1", "plan_sha256": args.plan_sha256, "pbr_report_sha256": sha256(formal),
        "view_manifest_sha256": plan["manifest"]["sha256"], "anchors_sha256": plan["anchors"]["sha256"],
        "qa_metrics_sha256": sha256(qa_source), "qa_reports_sha256": {
            k: sha256(formal if k == "pbr" else args.output / f"{k}-qa.json") for k in reports
        },
        "thresholds": reports["pbr"]["thresholds"], "geometry_rule": reports["pbr"]["geometry_rule"],
        "conditions": summary, "views": by_view, "anchor_context": spots, "first_missing_context": contexts,
        "transition_counts": dict(Counter(
            "/".join(kind for kind in KINDS[1:] if spot["measurement"][kind]["vendor_xy"] is None) or "none"
            for spot in spots
        )),
        "far_threshold_camera_z_m": far_cutoff, "near_edge_fraction_short_side": EDGE_FRACTION,
        "ratio_settings": ratio_settings, "figures": figures(spots, args.output),
    }
    write_json(args.output / "diagnosis.json", evidence)


if __name__ == "__main__":
    main()
