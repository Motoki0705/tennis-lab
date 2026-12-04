"""Report the coverage and QA failures of the fixed S1 floor relighting rule."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from make_request import write_json
from production_appearance import checked_path
from run_gsir import sha256
from s1_floor_ratio import PBR_LUMINANCE_FLOOR, REGIONS, RULE_NAME


def stripe_contrast(
    a0: np.ndarray, edited: np.ndarray, anchor: dict[str, Any], settings: Any
) -> list[dict[str, Any]]:
    from geometry_qa import (
        MIN_STD_FRACTION,
        MIN_STD_LINEAR,
        SEARCH_PX,
        prepare_intersection,
    )

    template, reason = prepare_intersection(a0, anchor, settings)
    if template is None:
        raise ValueError(
            f"Frozen A0 template missing during contrast diagnosis: {reason}"
        )
    x0, y0, x1, y1 = template.bounds
    r = SEARCH_PX
    crop = np.ascontiguousarray(
        edited[y0 - r : y1 + r, x0 - r : x1 + r], dtype=np.float32
    )
    values = []
    for index, mask in enumerate(template.masks, 1):
        weights = mask.astype(np.float32) / np.float32(np.count_nonzero(mask))
        mean = cv2.matchTemplate(crop, weights, cv2.TM_CCORR)
        variance = cv2.matchTemplate(crop * crop, weights, cv2.TM_CCORR) - mean**2
        reference_std = float(np.std(template.luminance[mask > 0]))
        edited_std = float(np.sqrt(max(0.0, variance.max())))
        fraction = edited_std / reference_std
        values.append(
            {
                "stripe": index,
                "a0_std": reference_std,
                "edited_max_std_in_qa_search": edited_std,
                "relative_to_a0": fraction,
                "below_min_linear_std": edited_std < MIN_STD_LINEAR,
                "below_min_relative_std": fraction < MIN_STD_FRACTION,
            }
        )
    return values


def draw_missing(
    directory: Path, missing: list[dict[str, Any]], a0_by_id: dict[str, bytes]
) -> list[dict[str, Any]]:
    from frozen_views import IMAGE_SIZE, decode_jpeg
    from matplotlib import pyplot as plt

    figures = []
    for start in range(0, len(missing), 6):
        panel = missing[start : start + 6]
        fig, axes = plt.subplots(
            len(panel), 2, squeeze=False, figsize=(7, 2.25 * len(panel) + 0.3)
        )
        for point, row in zip(panel, axes, strict=True):
            key = point["base_sample_id"]
            x, y = point["a0_xy"]
            width, height = IMAGE_SIZE
            left, right = max(0, round(x) - 27), min(width, round(x) + 28)
            top, bottom = max(0, round(y) - 27), min(height, round(y) + 28)
            for data, ax, label in zip(
                (a0_by_id[key], (directory / "edited" / f"{key}.jpg").read_bytes()),
                row,
                ("A0", "A0 with GS-IR ratio"),
                strict=True,
            ):
                image = decode_jpeg(data, IMAGE_SIZE)
                ax.imshow(image[top:bottom, left:right], interpolation="nearest")
                ax.plot(x - left, y - top, marker="+", c="#26e5f1", ms=8)
                ax.set_axis_off()
                detail = (
                    f"View {point['view_index']:02d} · {point['physical_name'].replace('_', ' ')}"
                    if label == "A0"
                    else point["reason"].replace("_", " ")
                )
                ax.set_title(f"{label}\n{detail}", fontsize=8)
        fig.tight_layout()
        output = directory / f"floor-ratio-missing-{start // 6 + 1:02d}.png"
        fig.savefig(output, dpi=150)
        plt.close(fig)
        figures.append(
            {"file": output.name, "sha256": sha256(output), "points": len(panel)}
        )
    return figures


def write_diagnosis(
    directory: Path,
    plan: dict[str, Any],
    base: dict[str, Any],
    plan_sha: str,
    records: list[dict[str, Any]],
    report: dict[str, Any],
    anchors: dict[str, Any],
) -> dict[str, Any]:
    from frozen_views import IMAGE_SIZE, FrozenViews
    from qa_anchors import LUMINANCE, FitSettings
    from qa_metrics import linear_rgb

    previous = json.loads(checked_path(plan["diagnosis"]).read_bytes())
    if (
        previous["view_manifest_sha256"],
        previous["anchors_sha256"],
        previous["pbr_report_sha256"],
    ) != (
        report["view_manifest_sha256"],
        report["anchors_sha256"],
        plan["formal_pbr_report"]["sha256"],
    ):
        raise ValueError("Previous anchor contexts are from a different QA inventory")
    contexts = {
        (p["base_sample_id"], p["physical_index"]): p
        for p in previous["anchor_context"]
    }
    frozen = FrozenViews.read(
        checked_path(base["manifest"]).parent, base["manifest"]["sha256"]
    )
    rows = frozen.calibration()
    settings = FitSettings(**anchors["fit_settings"])
    missing = []
    figures_a0 = {}
    details = []
    total = Counter({name: 0 for name in REGIONS})
    for index, (view, record, row, anchor) in enumerate(
        zip(report["views"], records, rows, anchors["views"], strict=True), 1
    ):
        key = row["base_sample_id"]
        if {
            view["base_sample_id"],
            record["base_sample_id"],
            anchor["base_sample_id"],
        } != {key} or (
            view["vendor_sha256"] != record["jpg_sha256"]
            or view["a0_jpeg_sha256"] != record["a0_jpeg_sha256"]
        ):
            raise ValueError("QA scored a different image or calibration view")
        total.update(record["region_counts"])
        details.append({"view_index": index, **record, "geometry": view["geometry"]})
        for point in view["points"]:
            if point["a0_xy"] is None or point["vendor_xy"] is not None:
                continue
            physical = point["physical_index"]
            ctx = contexts[key, physical]
            if ctx["a0_xy"] != point["a0_xy"]:
                raise ValueError("Frozen A0 anchor position changed")
            pixel = next(p for p in record["points"] if p["physical_index"] == physical)
            visibility = pixel["sun_visibility"]
            info = {
                **{
                    field: ctx[field]
                    for field in (
                        "physical_name",
                        "camera_depth_m",
                        "far",
                        "near_edge",
                        "image_border_native_px",
                    )
                },
                **pixel,
                "view_index": index,
                "base_sample_id": key,
                "a0_xy": point["a0_xy"],
                "reason": point["reason"],
                "shadow": None if visibility is None else visibility < 0.5,
                "on_unedited_pixel": pixel["region"] != "edited",
            }
            if key not in figures_a0:
                figures_a0[key] = frozen.a0(row)[0]
            if info["shadow"] and point["reason"].startswith("edge_low_contrast_line_"):
                a0 = linear_rgb(figures_a0[key], IMAGE_SIZE) @ LUMINANCE
                edited = (
                    linear_rgb(
                        (directory / "edited" / f"{key}.jpg").read_bytes(), IMAGE_SIZE
                    )
                    @ LUMINANCE
                )
                info["stripe_contrast"] = stripe_contrast(
                    a0, edited, anchor["points"][physical], settings
                )
            missing.append(info)
    pixels = total.total()
    result = {
        "schema": "tennis_s1_floor_ratio_qa_diagnosis_v1",
        "rule": RULE_NAME,
        "pbr_luminance_floor": PBR_LUMINANCE_FLOOR,
        "plan_sha256": plan_sha,
        "source_plan_sha256": plan["source_plan"]["sha256"],
        "calibration_render_receipt_sha256": plan["calibration_render_receipt"][
            "sha256"
        ],
        "view_manifest_sha256": report["view_manifest_sha256"],
        "anchors_sha256": report["anchors_sha256"],
        "geometry_qa_sha256": sha256(directory / "geometry-qa.json"),
        "geometry_rule": report["geometry_rule"],
        "thresholds": report["thresholds"],
        "passed": report["passed"],
        "checks": report["checks"],
        "geometry": report["geometry"],
        "far_threshold_camera_z_m": previous["far_threshold_camera_z_m"],
        "near_edge_fraction_short_side": previous["near_edge_fraction_short_side"],
        "coverage": {
            "pixels": pixels,
            "region_counts": dict(total),
            "unedited_fraction": 1 - total["edited"] / pixels,
            "unedited_projected_floor_fraction": 1
            - total["edited"] / (pixels - total["outside_projected_floor"]),
            "changed_rgb8_pixels": sum(
                record["changed_rgb8_pixels"] for record in records
            ),
        },
        "missing_reasons": dict(Counter(p["reason"] for p in missing)),
        "missing_points": missing,
        "views": details,
        "figures": draw_missing(directory, missing, figures_a0),
    }
    if len(missing) != report["geometry"]["vendor_missing"]:
        raise ValueError("The classified misses do not match the common QA result")
    write_json(directory / "diagnosis.json", result)
    return result
