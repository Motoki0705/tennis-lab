"""Check fixed court intersections, cast-shadow probes and exposure controls for S1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from run_gsir import check_file, read_json, sha256, write_once

LUMINANCE = np.array([0.2126, 0.7152, 0.0722])


def rgb_image(path: Path) -> NDArray[np.uint8]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode {path}")
    return image[..., ::-1]


def window(array: NDArray[Any], box: list[int]) -> NDArray[Any]:
    x0, y0, x1, y1 = box
    height, width = array.shape[:2]
    if not 0 <= x0 < x1 <= width or not 0 <= y0 < y1 <= height:
        raise ValueError(f"Window {box} falls outside {width}x{height}")
    return array[y0:y1, x0:x1]


def match_intersection(
    reference: NDArray[np.uint8],
    test: NDArray[np.uint8],
    xy: list[int],
    template_radius: int,
    search_radius: int,
    min_correlation: float,
) -> dict[str, Any]:
    if reference.shape != test.shape or reference.ndim != 3 or reference.shape[2] != 3:
        raise ValueError("The reference and redraw must have matching RGB dimensions")
    if template_radius < 2 or search_radius < 1 or not 0 < min_correlation <= 1:
        raise ValueError("Invalid registration settings")
    x, y = xy
    r, s = template_radius, template_radius + search_radius
    template = window(reference, [x - r, y - r, x + r + 1, y + r + 1]) @ LUMINANCE
    local = window(test, [x - s, y - s, x + s + 1, y + s + 1]) @ LUMINANCE
    if template.std() < 1:
        raise ValueError(f"Flat reference intersection at {xy}")
    scores = cv2.matchTemplate(local.astype(np.float32), template.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    _, correlation, _, (u, v) = cv2.minMaxLoc(scores)
    candidates = scores.copy()
    candidates[max(0, v - 1) : v + 2, max(0, u - 1) : u + 2] = -1
    if correlation < min_correlation or correlation - candidates.max() < 0.015:
        return {"status": "missing", "reason": "no unique match", "correlation": correlation}
    if u in (0, scores.shape[1] - 1) or v in (0, scores.shape[0] - 1):
        return {"status": "missing", "reason": "at search boundary", "correlation": correlation}
    dx, dy = u - search_radius, v - search_radius
    size = max(reference.shape[:2])
    return {
        "status": "matched",
        "xy_native_px": [x + dx, y + dy],
        "shift_512_px": float(np.hypot(dx, dy) * 512 / size),
        "correlation": correlation,
    }


def light_probes(data: dict[str, NDArray[Any]], probes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for probe in probes:
        box = probe["box"]
        support = window(data["support"], box)
        coverage = window(data["shadow_coverage"], box)
        visible = window(data["shadow_visibility"], box)
        if not support.all() or not coverage.all():
            result.append({"id": probe["id"], "status": "missing", "reason": "incomplete receiver support"})
            continue
        fraction = float(np.median(visible))
        low, high = probe["visibility_range"]
        if not 0 <= low <= high <= 1:
            raise ValueError("A visibility interval must lie in [0, 1]")
        direct = window(data["direct"], box) @ LUMINANCE
        sky = window(data["sky_only"], box) @ LUMINANCE
        result.append(
            {
                "id": probe["id"],
                "status": "pass" if low <= fraction <= high else "unexpected visibility",
                "median_disk_visibility": fraction,
                "median_direct_y_linear": float(np.median(direct)),
                "median_sky_y_linear": float(np.median(sky)),
            }
        )
    return result


def color_stats(images: dict[str, NDArray[np.uint8]], box: list[int]) -> dict[str, Any]:
    result = {}
    for key, image in images.items():
        rgb = window(image, box)
        y = rgb @ LUMINANCE
        result[key] = {
            "rgb_median_8bit": np.median(rgb, axis=(0, 1)).tolist(),
            "display_luminance_p10_p50_p90": np.quantile(y, [0.1, 0.5, 0.9]).tolist(),
            "black_or_white_clip_fraction": float(np.mean((y <= 1) | (y >= 254))),
        }
    return result


def old_shadow_contrast(
    data: dict[str, NDArray[Any]], pairs: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    result = []
    for pair in pairs:
        boxes = pair["boxes"]
        if len(boxes) != 2:
            raise ValueError("An old shadow check needs a dark and a lit box")
        dark, lit = boxes
        if not all(window(data["support"], box).all() for box in boxes):
            result.append({"id": pair["id"], "status": "missing", "reason": "incomplete camera support"})
            continue
        contrast = {}
        for field in ("albedo", "sky_only", "direct"):
            y = data[field] @ LUMINANCE
            a = float(np.median(window(y, dark)))
            b = float(np.median(window(y, lit)))
            contrast[field] = (b - a) / max(b + a, 1e-8)
        result.append({"id": pair["id"], "status": "measured", "normalized_contrast": contrast})
    return result


def validate_arrays(data: dict[str, NDArray[Any]], shape: tuple[int, int]) -> None:
    for field in ("linear", "direct", "albedo", "sky_only"):
        array = data[field]
        if array.shape != (*shape, 3) or array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError(f"invalid QA array {field}")
    for field in ("support", "shadow_coverage", "shadow_visibility"):
        array = data[field]
        if array.shape != shape or not np.isfinite(array).all() or not ((array >= 0) & (array <= 1)).all():
            raise ValueError(f"invalid QA mask {field}")
    if not np.allclose(data["sky_only"] + data["direct"], data["linear"], rtol=1e-6, atol=1e-7):
        raise ValueError("The recorded linear render does not close its sky plus direct decomposition")


def inspect_view(row: dict[str, Any], root: Path, plan: dict[str, Any]) -> dict[str, Any]:
    files = {}
    for key, ref in row["files"].items():
        path = root / ref["path"]
        check_file(path, ref["sha256"])
        files[key] = path
    a0 = rgb_image(files["reference"])
    controls = {field: rgb_image(files[field]) for field in ("no_edit_sh", "no_edit_pbr", "sun")}
    if any(image.shape != a0.shape for image in controls.values()):
        raise ValueError("QA expects matching native camera resolutions")
    with np.load(files["arrays"], allow_pickle=False) as arrays:
        data = {key: arrays[key] for key in arrays.files}
    validate_arrays(data, a0.shape[:2])
    registrations = {}
    for field in ("no_edit_sh", "no_edit_pbr"):
        registrations[field] = [
            {
                "id": anchor["id"],
                **match_intersection(
                    a0, controls[field], anchor["xy_reference_native_px"], **plan["registration"]
                ),
            }
            for anchor in row["intersections"]
        ]
    return {
        "base_sample_id": row["base_sample_id"],
        "light_id": row["light_id"],
        "intersections": registrations,
        "shadow_probes": light_probes(data, row["shadow_probes"]),
        "old_shadow": old_shadow_contrast(data, row["old_shadow_pairs"]),
        "color": {roi["id"]: color_stats({"A0": a0, **controls}, roi["box"]) for roi in row["color_rois"]},
    }


def run_qa(plan: dict[str, Any], root: Path) -> dict[str, Any]:
    ids = [(row["base_sample_id"], row["light_id"]) for row in plan["views"]]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("The QA plan must name unique nonempty view/light pairs")
    if plan["mode"] == "calibration" and len({key for key, _ in ids}) != 32:
        raise ValueError("The B00 calibration plan must cover exactly 32 frozen views")
    checked = []
    failures = []
    for row in plan["views"]:
        try:
            checked.append(inspect_view(row, root, plan))
        except (OSError, KeyError, TypeError, ValueError, cv2.error) as error:
            failures.append({"base_sample_id": row["base_sample_id"], "light_id": row["light_id"], "reason": str(error)})
    fields = {}
    for field in ("no_edit_sh", "no_edit_pbr"):
        matched = [entry for view in checked for entry in view["intersections"][field]]
        shifts = [entry["shift_512_px"] for entry in matched if entry["status"] == "matched"]
        fields[field] = {
            "matched": len(shifts),
            "missing": len(matched) - len(shifts),
            "p50_px": float(np.median(shifts)) if shifts else None,
            "p95_px": float(np.quantile(shifts, 0.95)) if shifts else None,
            "max_px": max(shifts, default=None),
            "pass": bool(shifts) and len(matched) == len(shifts) and bool(np.quantile(shifts, 0.95) <= 2),
        }
    probes = [probe for view in checked for probe in view["shadow_probes"]]
    return {
        "schema": "tennis_s1_qa_report_v1",
        "checked": checked,
        "failed": failures,
        "projection": fields,
        "shadow_pass": bool(probes) and all(probe["status"] == "pass" for probe in probes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("plan", "root", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    check_file(args.plan, args.plan_sha256)
    plan = read_json(args.plan, "tennis_s1_qa_plan_v1")
    report = run_qa(plan, args.root)
    report["plan_sha256"] = sha256(args.plan)
    write_once(args.output, (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    if report["failed"] or not report["shadow_pass"] or not all(row["pass"] for row in report["projection"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
