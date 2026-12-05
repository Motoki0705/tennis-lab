"""Compare A2 with A1 using the same 32 B00 views and physical intersections."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from make_request import write_json
from production_appearance import checked_path, completed
from run_gsir import check_file, read_json, sha256
from s1_floor_ratio import EDITED, LUMA, PBR_LUMINANCE_FLOOR, floor_depth_regions


def legacy_gains(
    base: dict[str, Any],
    base_root: Path,
    records: list[dict[str, Any]],
) -> list[np.ndarray]:
    receipt, request = completed(base_root, "qa", base)
    cameras = read_json(
        Path(base["config"]["scene"]) / "cameras/calibration.json",
        "court_weather_sun_cameras_v1",
    )["cameras"]
    receiver = read_json(
        checked_path(base["shadow"]["receiver_plan"]), "tennis_s1_shadow_receivers_v1"
    )
    gains = []
    for record, camera, pair in zip(records, cameras, request["views"], strict=True):
        key = record["base_sample_id"]
        if {camera["base_sample_id"], pair["base_sample_id"]} != {key}:
            raise ValueError("A1 gain inventory differs from the frozen views")
        relative = f"render/{key}--{pair['light_id']}.npz"
        raw = base_root / "qa" / relative
        check_file(raw, receipt["output_files"][relative])
        with np.load(raw, allow_pickle=False) as data:
            floor = floor_depth_regions(
                data["points_nht"],
                data["support"],
                data["shadow_coverage"],
                camera,
                receiver,
            )
            denominator = data["no_edit_pbr"] @ LUMA
            affected = (floor == EDITED) & (denominator >= PBR_LUMINANCE_FLOOR)
            gain = (data["linear"] @ LUMA)[affected] / denominator[affected]
        if len(gain) != record["region_counts"]["edited"]:
            raise ValueError("A1 gain count changed from the original evaluation")
        gains.append(gain)
    return gains


def coverage(records: list[dict[str, Any]]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    for row in records:
        counts.update(row["region_counts"])
    pixels = counts.total()
    floor = pixels - counts["outside_projected_floor"]
    return {
        "region_counts": dict(counts),
        "pixels": pixels,
        "projected_floor_pixels": floor,
        "edited_floor_fraction": counts["edited"] / floor if floor else None,
        "edited_image_fraction": counts["edited"] / pixels,
        "zero_edit_views": [
            row["base_sample_id"]
            for row in records
            if not row["region_counts"]["edited"]
        ],
    }


def percentiles(gains: list[np.ndarray]) -> list[float] | None:
    merged = np.concatenate(gains)
    return np.percentile(merged, [5, 50, 95]).tolist() if merged.size else None


def comparison_figure(
    directory: Path,
    a1_dir: Path,
    missing: list[dict[str, Any]],
    frozen: Any,
    records: list[dict[str, Any]],
) -> dict[str, str]:
    from frozen_views import IMAGE_SIZE, decode_jpeg
    from matplotlib import pyplot as plt

    rows = {row["base_sample_id"]: row for row in frozen.calibration()}
    by_id = {row["base_sample_id"]: row["jpg_sha256"] for row in records}
    figure, axes = plt.subplots(
        len(missing), 3, squeeze=False, figsize=(7.2, 1.9 * len(missing))
    )
    width, height = IMAGE_SIZE
    for point, panel in zip(missing, axes, strict=True):
        key = point["base_sample_id"]
        x, y = point["a0_xy"]
        left, right = max(0, round(x) - 27), min(width, round(x) + 28)
        top, bottom = max(0, round(y) - 27), min(height, round(y) + 28)
        a1_image = a1_dir / "edited" / f"{key}.jpg"
        check_file(a1_image, by_id[key])
        inputs = (
            frozen.a0(rows[key])[0],
            a1_image.read_bytes(),
            (directory / "edited" / f"{key}.jpg").read_bytes(),
        )
        for ax, label, data in zip(panel, ("A0", "A1", "A2"), inputs, strict=True):
            image = decode_jpeg(data, IMAGE_SIZE)
            ax.imshow(image[top:bottom, left:right], interpolation="nearest")
            ax.plot(x - left, y - top, "+", color="#26e5f1", ms=8)
            ax.set_title(f"{label} · view {point['view_index']:02d}", fontsize=9)
            ax.axis("off")
    figure.tight_layout()
    target = directory / "floor-irradiance-a1-intersections.png"
    figure.savefig(target, dpi=140)
    plt.close(figure)
    return {"file": target.name, "sha256": sha256(target)}


def compare(
    directory: Path,
    plan: dict[str, Any],
    base: dict[str, Any],
    base_root: Path,
    plan_sha: str,
    records: list[dict[str, Any]],
    gains: list[np.ndarray],
    report: dict[str, Any],
) -> dict[str, Any]:
    from frozen_views import FrozenViews

    old_path = checked_path(plan["a1_diagnosis"])
    old = read_json(old_path, "tennis_s1_floor_ratio_qa_diagnosis_v1")
    if (
        old["geometry_rule"] != report["geometry_rule"]
        or old["thresholds"] != report["thresholds"]
        or old["anchors_sha256"] != report["anchors_sha256"]
        or old["view_manifest_sha256"] != report["view_manifest_sha256"]
    ):
        raise ValueError("A1 and A2 must share the frozen geometry QA")
    view_manifest = checked_path(base["manifest"])
    frozen = FrozenViews.read(view_manifest.parent, base["manifest"]["sha256"])
    anchors = json.loads(checked_path(base["anchors"]).read_bytes())
    old_gains = legacy_gains(base, base_root, old["views"])
    missing, views = [], []
    for index, (a1, a2, view, anchor, first_gain) in enumerate(
        zip(
            old["views"],
            records,
            report["views"],
            anchors["views"],
            old_gains,
            strict=True,
        ),
        1,
    ):
        key = view["base_sample_id"]
        if {a1["base_sample_id"], a2["base_sample_id"], anchor["base_sample_id"]} != {
            key
        } or (
            view["a0_jpeg_sha256"] != a1["a0_jpeg_sha256"]
            or view["a0_jpeg_sha256"] != a2["a0_jpeg_sha256"]
            or view["vendor_sha256"] != a2["jpg_sha256"]
        ):
            raise ValueError("Comparison has a changed calibration view or JPEG")
        views.append(
            {
                "view_index": index,
                "base_sample_id": key,
                "a0_anchors": view["geometry"]["a0_anchors"],
                "a1": {
                    **coverage([a1]),
                    "geometry": a1["geometry"],
                    "gain_p5_p50_p95": percentiles([first_gain]),
                },
                "a2": {
                    **coverage([a2]),
                    "geometry": view["geometry"],
                    "gain_p5_p50_p95": a2["gain_percentiles"],
                    "jpeg_sha256": a2["jpg_sha256"],
                },
            }
        )
        for point in view["points"]:
            if point["a0_xy"] is not None and point["vendor_xy"] is None:
                name = anchor["points"][point["physical_index"]]["physical_name"]
                missing.append(
                    {
                        "view_index": index,
                        "physical_name": name,
                        "base_sample_id": key,
                        **point,
                    }
                )
    if len(missing) != report["geometry"]["vendor_missing"]:
        raise ValueError("A2 misses do not match the official QA count")
    figure = comparison_figure(
        directory, old_path.parent, old["missing_points"], frozen, old["views"]
    )
    summary = {
        "a1": {
            "geometry": old["geometry"],
            "coverage": coverage(old["views"]),
            "gain_p5_p50_p95": percentiles(old_gains),
            "missing_reasons": old["missing_reasons"],
        },
        "a2": {
            "passed": report["passed"],
            "checks": report["checks"],
            "geometry": report["geometry"],
            "coverage": coverage(records),
            "gain_p5_p50_p95": percentiles(gains),
            "missing_reasons": dict(Counter(point["reason"] for point in missing)),
        },
    }
    write_json(
        directory / "diagnosis.json",
        {
            "schema": "tennis_s1_floor_irradiance_qa_v1",
            "plan_sha256": plan_sha,
            "geometry_rule": report["geometry_rule"],
            "thresholds": report["thresholds"],
            "a1_diagnosis_sha256": plan["a1_diagnosis"]["sha256"],
            "report_sha256": sha256(directory / "geometry-qa.json"),
            **summary,
            "views": views,
            "a2_missing_points": missing,
            "comparison_figure": figure,
        },
    )
    return summary
