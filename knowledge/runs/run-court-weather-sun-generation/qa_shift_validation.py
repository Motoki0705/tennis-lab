"""Measure court intersection repeatability on translated, frozen A0 frames."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from frozen_views import IMAGE_SIZE, FrozenViews, sha256
from geometry_qa import GEOMETRY_RULE, match_intersection, prepare_intersection
from qa_anchors import (
    ANCHOR_SCHEMA,
    LUMINANCE,
    FitSettings,
    LocalLine,
    fit_intersection,
)
from qa_metrics import linear_rgb

from src.synthetic_data_generation.dataset.court.scale.publication import read_json
from src.utils.io import save_json_atomic


def _summary(errors: list[float], failures: Counter[str]) -> dict[str, Any]:
    missing = sum(failures.values())
    total = len(errors) + missing
    if total == 0:
        raise ValueError("Known shifts require at least one detected A0 intersection.")
    stages: Counter[str] = Counter()
    for reason, count in failures.items():
        bucket = reason.removeprefix("a0_template_")
        stage = (
            "accept"
            if bucket
            in {"intersection_outside_search", "fitted_intersection_out_of_frame"}
            else bucket.split("_", 1)[0]
        )
        stages[stage] += count
    return {
        "anchors": total,
        "missing": missing,
        "missing_fraction": missing / total,
        "median_error_px512": float(np.median(errors)) if errors else None,
        "p95_error_px512": float(np.percentile(errors, 95)) if errors else None,
        "missing_by_reason": dict(sorted(failures.items())),
        "missing_by_stage": dict(sorted(stages.items())),
    }


def validate(views: FrozenViews, anchors_path: Path) -> dict[str, Any]:
    anchors = read_json(anchors_path)
    if (
        anchors["schema"],
        anchors["view_manifest_sha256"],
        anchors["image_size_wh"],
    ) != (
        ANCHOR_SCHEMA,
        views.sha,
        list(IMAGE_SIZE),
    ):
        raise ValueError("QA anchors do not match the frozen views.")
    settings = FitSettings(**anchors["fit_settings"])
    offsets = [(0, 0)] + [
        (x * k, y * k)
        for x, y in ((1, 0), (0, 1), (1, 1), (1, -1))
        for k in (-3, -2, -1, 1, 2, 3)
    ]
    methods = ("legacy_projected_center", "legacy_a0_center", GEOMETRY_RULE)
    failures: dict[tuple[tuple[int, int], str], Counter[str]] = defaultdict(Counter)
    errors: dict[tuple[tuple[int, int], str], list[float]] = defaultdict(list)
    scale = 512 / max(IMAGE_SIZE)
    for row, anchor in zip(views.calibration(), anchors["views"], strict=True):
        if (anchor["base_sample_id"], anchor["a0_jpeg_sha256"]) != (
            row["base_sample_id"],
            row["a0_jpeg"]["sha256"],
        ):
            raise ValueError("A0 anchor order/hash does not match the frozen view.")
        a0 = np.asarray(
            linear_rgb(views.a0(row)[0], IMAGE_SIZE) @ LUMINANCE, dtype=np.float32
        )
        points = [p for p in anchor["points"] if p["a0_xy"] is not None]
        prepared = [prepare_intersection(a0, p, settings) for p in points]
        lines = [[LocalLine(**line) for line in point["lines"]] for point in points]
        for offset in offsets:
            dx, dy = np.asarray(offset, dtype=np.float64) / scale
            shifted = cv2.warpAffine(
                a0,
                np.array([[1, 0, dx], [0, 1, dy]]),
                IMAGE_SIZE,
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            for p, local_lines, (template, template_reason) in zip(
                points, lines, prepared, strict=True
            ):
                expected = np.asarray(p["a0_xy"]) + [dx, dy]
                legacy = [
                    fit_intersection(shifted, origin, local_lines, settings)[:2]
                    for origin in (p["projected_xy"], p["a0_xy"])
                ]
                new = (
                    match_intersection(shifted, template)
                    if template is not None
                    else (None, template_reason)
                )
                for method, (observed, reason) in zip(
                    methods, (*legacy, new), strict=True
                ):
                    if observed is None:
                        if reason is None:
                            raise ValueError("Missing reason for failed fitting.")
                        failures[offset, method][reason] += 1
                    else:
                        errors[offset, method].append(
                            float(np.linalg.norm(np.subtract(observed, expected)))
                            * scale
                        )
    records = [
        {
            "dx_px512": x,
            "dy_px512": y,
            **{m: _summary(errors[(x, y), m], failures[(x, y), m]) for m in methods},
        }
        for x, y in offsets
    ]
    primary = [offset for offset in offsets if max(map(abs, offset)) <= 2]
    pooled = {}
    for method in methods:
        all_errors = [e for p in primary for e in errors[p, method]]
        all_failures: Counter[str] = Counter()
        for p in primary:
            all_failures.update(failures[p, method])
        pooled[method] = _summary(all_errors, all_failures)
    return {
        "view_manifest_sha256": views.sha,
        "qa_anchors_sha256": sha256(anchors_path.read_bytes()),
        "warp": "cv2.INTER_LINEAR, BORDER_REPLICATE on decoded linear luminance",
        "pooled_within_two_px512": pooled,
        "shifts": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--view-manifest-sha256", required=True)
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    views = FrozenViews.read(args.inputs, args.view_manifest_sha256)
    output = args.output.resolve()
    if output.is_relative_to(views.root) or output.exists():
        raise ValueError("Use a new validation report path outside the frozen inputs.")
    cv2.setNumThreads(1)
    print(save_json_atomic(validate(views, args.anchors), output))


if __name__ == "__main__":
    main()
