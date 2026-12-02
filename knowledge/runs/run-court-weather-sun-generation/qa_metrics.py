"""Measure fixed A0/vendor no-edit QA in the native B00 raster."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from collections import Counter
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from composite import srgb_to_linear
from frozen_views import IMAGE_SIZE, FrozenViews, decode_jpeg, sha256
from geometry_qa import (
    EDGE_MARGIN_PX,
    GEOMETRY_RULE,
    MAX_MISSING_FRACTION,
    MIN_CORRELATION,
    MIN_STD_FRACTION,
    MIN_STD_LINEAR,
    SEARCH_PX,
    match_intersection,
    prepare_intersection,
)
from qa_anchors import ANCHOR_SCHEMA, LUMINANCE, FitSettings

from src.synthetic_data_generation.dataset.court.scale.publication import contained
from src.utils.io import save_json_atomic

METRIC_SCHEMA = "court_weather_sun_qa_metrics_v2"


def read_linear_exr(path: Path, size: tuple[int, int]) -> np.ndarray:
    """Decode linear RGB without a transfer function or integer quantization."""
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,pix_fmt",
            "-of",
            "json",
            str(path),
        ],
        timeout=15,
    )
    [stream] = json.loads(probe)["streams"]
    if stream["codec_name"] != "exr" or stream["pix_fmt"] not in {
        "gbrpf32le",
        "gbrapf32le",
    }:
        raise ValueError("Expected an RGB or RGBA OpenEXR.")
    if (stream["width"], stream["height"]) != size:
        raise ValueError("EXR dimensions differ from the frozen camera.")
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-pix_fmt",
            stream["pix_fmt"],
            "-c:v",
            "rawvideo",
            "-threads:v",
            "1",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        timeout=20,
    )
    width, height = size
    channels = 4 if stream["pix_fmt"] == "gbrapf32le" else 3
    if len(raw) != width * height * channels * 4:
        raise ValueError("Invalid float RGB raster length from EXR.")
    gbr = np.frombuffer(raw, dtype="<f4").reshape(channels, height, width)
    rgb: np.ndarray = gbr[[2, 0, 1]].transpose(1, 2, 0)
    return rgb


def linear_rgb(jpeg: bytes, size: tuple[int, int]) -> np.ndarray:
    return srgb_to_linear(decode_jpeg(jpeg, size).astype(np.float32) / 255)


def _display_lab(rgb: np.ndarray) -> tuple[float, float, float]:
    # D65/sRGB primaries. Lab uses the display range; raw HDR is reported separately.
    xyz = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ]
    ) @ np.clip(rgb, 0, 1)
    xyz /= [0.95047, 1.0, 1.08883]
    d = 6 / 29
    x, y, z = np.where(xyz > d**3, np.cbrt(xyz), xyz / (3 * d**2) + 4 / 29)
    return float(116 * y - 16), float(500 * (x - y)), float(200 * (y - z))


def delta_e_00(
    first: tuple[float, float, float], second: tuple[float, float, float]
) -> float:
    """CIEDE2000 with unit weighting, using hue angles in degrees."""
    l1, a1, b1 = first
    l2, a2, b2 = second
    chroma = (math.hypot(a1, b1) + math.hypot(a2, b2)) / 2
    g = 0.5 * (1 - math.sqrt(chroma**7 / (chroma**7 + 25**7)))
    a1, a2 = (1 + g) * a1, (1 + g) * a2
    c1, c2 = math.hypot(a1, b1), math.hypot(a2, b2)
    h1 = math.degrees(math.atan2(b1, a1)) % 360 if c1 else 0.0
    h2 = math.degrees(math.atan2(b2, a2)) % 360 if c2 else 0.0
    hue_difference = h2 - h1
    hue_sum = h1 + h2
    if c1 * c2 == 0:
        delta_hue, mean_hue = 0.0, hue_sum
    elif abs(hue_difference) <= 180:
        delta_hue, mean_hue = hue_difference, hue_sum / 2
    else:
        delta_hue = hue_difference - math.copysign(360, hue_difference)
        mean_hue = (hue_sum + 360) / 2 if hue_sum < 360 else (hue_sum - 360) / 2
    delta_h = 2 * math.sqrt(c1 * c2) * math.sin(math.radians(delta_hue / 2))
    mean_l = (l1 + l2) / 2
    mean_c = (c1 + c2) / 2
    t = (
        1
        - 0.17 * math.cos(math.radians(mean_hue - 30))
        + 0.24 * math.cos(math.radians(2 * mean_hue))
        + 0.32 * math.cos(math.radians(3 * mean_hue + 6))
        - 0.20 * math.cos(math.radians(4 * mean_hue - 63))
    )
    lightness = (mean_l - 50) ** 2
    s_l = 1 + 0.015 * lightness / math.sqrt(20 + lightness)
    s_c = 1 + 0.045 * mean_c
    s_h = 1 + 0.015 * mean_c * t
    rotation = 30 * math.exp(-(((mean_hue - 275) / 25) ** 2))
    r_t = (
        -2
        * math.sqrt(mean_c**7 / (mean_c**7 + 25**7))
        * math.sin(math.radians(2 * rotation))
    )
    dl, dc, dh = (l2 - l1) / s_l, (c2 - c1) / s_c, delta_h / s_h
    return math.sqrt(max(0.0, dl**2 + dc**2 + dh**2 + r_t * dc * dh))


def measure_points(
    luminance: np.ndarray | None,
    points: list[dict[str, Any]],
    settings: FitSettings,
    native_size: tuple[int, int],
    *,
    reference_luminance: np.ndarray,
) -> list[dict[str, Any]]:
    scale = 512 / max(native_size)
    results = []
    for point in points:
        reference = point["a0_xy"]
        fitted, distance = None, None
        if reference is None:
            reason = "a0_" + point["reason"]
        elif luminance is None:
            reason = "vendor_frame_unavailable"
        else:
            template, reason = prepare_intersection(
                reference_luminance, point, settings
            )
            if template is not None:
                fitted, reason = match_intersection(luminance, template)
            if fitted is not None:
                distance = math.dist(reference, fitted) * scale
        results.append(
            {
                "physical_index": point["physical_index"],
                "a0_xy": reference,
                "vendor_xy": fitted,
                "displacement_px512": distance,
                "reason": reason,
            }
        )
    return results


def geometry_summary(points: list[dict[str, Any]]) -> dict[str, Any]:
    distances = [
        p["displacement_px512"] for p in points if p["displacement_px512"] is not None
    ]
    anchored = sum(p["a0_xy"] is not None for p in points)
    return {
        "a0_anchors": anchored,
        "a0_missing": len(points) - anchored,
        "paired": len(distances),
        "vendor_missing": anchored - len(distances),
        "vendor_missing_fraction": (anchored - len(distances)) / anchored
        if anchored
        else None,
        "p50_px512": float(np.percentile(distances, 50)) if distances else None,
        "p95_px512": float(np.percentile(distances, 95)) if distances else None,
        "max_px512": max(distances) if distances else None,
        "missing_reasons": dict(
            Counter(p["reason"] for p in points if p["reason"] is not None)
        ),
    }


def _raster_quality(rgb: np.ndarray, mask: np.ndarray, dark: float) -> dict[str, Any]:
    pixels = rgb[mask]
    finite = np.isfinite(pixels).all(axis=1)
    valid = pixels[finite]
    count = len(pixels)
    black = np.all((valid >= 0) & (valid <= dark), axis=1)
    low, high = (valid <= 0).any(axis=1), (valid >= 1).any(axis=1)
    return {
        "pixels": count,
        "nonfinite_pixels": count - len(valid),
        "finite_fraction": len(valid) / count if count else None,
        "black_fraction": int(black.sum()) / count if count else None,
        "clip_low_fraction": int(low.sum()) / count if count else None,
        "clip_high_fraction": int(high.sum()) / count if count else None,
        "clip_fraction": int((low | high).sum()) / count if count else None,
    }


def _median_luma(rgb: np.ndarray, mask: np.ndarray) -> float | None:
    selected = rgb[mask]
    return float(np.median(selected @ LUMINANCE)) if len(selected) else None


def _contrast(rgb: np.ndarray, line: np.ndarray, surface: np.ndarray) -> dict[str, Any]:
    high, low = _median_luma(rgb, line), _median_luma(rgb, surface)
    contrast = None
    if high is not None and low is not None and high + low > 0:
        contrast = (high - low) / (high + low)
    return {
        "line_pixels": int(line.sum()),
        "surface_pixels": int(surface.sum()),
        "line_median_y": high,
        "surface_median_y": low,
        "contrast": contrast,
    }


def measure_color(
    a0: np.ndarray,
    vendor: np.ndarray,
    masks: dict[str, np.ndarray],
    patches: list[str],
    black_level: float,
    roi_info: dict[str, Any],
) -> dict[str, Any]:
    paired = np.isfinite(a0).all(axis=2) & np.isfinite(vendor).all(axis=2)
    line = masks["line_core"] & paired
    surface = masks["court_near_line"] & paired
    colors = {}
    for name in patches:
        mask = masks[name] & paired
        color_diff = None
        if mask.any():
            a0_lab = _display_lab(np.median(a0[mask], axis=0))
            vendor_lab = _display_lab(np.median(vendor[mask], axis=0))
            color_diff = delta_e_00(a0_lab, vendor_lab)
        colors[name] = {
            "pixels": int(masks[name].sum()),
            "paired_pixels": int(mask.sum()),
            "a0_median_y": _median_luma(a0, mask),
            "vendor_median_y": _median_luma(vendor, mask),
            "delta_e_00": color_diff,
            "needs_review": roi_info[name]["needs_review"],
        }
    regions = {
        "whole_frame": np.ones(paired.shape, dtype=bool),
        **{name: mask for name, mask in masks.items() if name.startswith("court-")},
    }
    quality = {}
    for name, mask in regions.items():
        new_black = paired & np.all((vendor >= 0) & (vendor <= black_level), axis=2)
        new_black &= ~np.all((a0 >= 0) & (a0 <= black_level), axis=2)
        count = int(mask.sum())
        quality[name] = {
            "a0": _raster_quality(a0, mask, black_level),
            "vendor": _raster_quality(vendor, mask, black_level),
            "new_black_fraction": int((new_black & mask).sum()) / count
            if count
            else None,
        }
    return {
        "raster_quality": quality,
        "contrast": {
            "a0": _contrast(a0, line, surface),
            "vendor": _contrast(vendor, line, surface),
        },
        "patches": colors,
    }


def _read_masks(root: Path, anchor: dict[str, Any]) -> dict[str, np.ndarray]:
    raw = contained(root, anchor["mask_file"]).read_bytes()
    if sha256(raw) != anchor["mask_sha256"]:
        raise ValueError(f"Frozen ROI masks changed for {anchor['base_sample_id']}.")
    with np.load(BytesIO(raw), allow_pickle=False) as arrays:
        masks = {name: arrays[name] for name in arrays.files}
    if masks.keys() != anchor["rois"].keys() or any(
        mask.shape != IMAGE_SIZE[::-1]
        or mask.dtype != bool
        or int(mask.sum()) != anchor["rois"][name]["pixels"]
        for name, mask in masks.items()
    ):
        raise ValueError("Frozen ROI metadata disagrees with masks.")
    return masks


def evaluate(
    views: FrozenViews,
    anchors_path: Path,
    vendor_dir: Path,
    *,
    vendor_format: str,
    max_p95_px: float,
    max_missing: int | None,
    black_level: float,
    patches: list[str],
) -> dict[str, Any]:
    if not (
        math.isfinite(max_p95_px)
        and max_p95_px >= 0
        and (max_missing is None or max_missing >= 0)
        and 0 <= black_level < 1
    ):
        raise ValueError("Invalid QA thresholds.")
    if vendor_format not in {"jpeg", "linear-exr"}:
        raise ValueError("Unsupported vendor image format.")
    anchors_raw = anchors_path.read_bytes()
    anchors = json.loads(anchors_raw)
    if (
        anchors["schema"],
        anchors["view_manifest_sha256"],
        anchors["image_size_wh"],
    ) != (ANCHOR_SCHEMA, views.sha, list(IMAGE_SIZE)):
        raise ValueError("QA anchors do not match the frozen views.")
    rows = views.calibration()
    settings = FitSettings(**anchors["fit_settings"])
    suffix = ".jpg" if vendor_format == "jpeg" else ".exr"
    expected = {row["base_sample_id"] + suffix for row in rows}
    present = {path.name for path in vendor_dir.iterdir()}
    extra = sorted(present - expected)
    results = []
    for row, anchor in zip(rows, anchors["views"], strict=True):
        key = row["base_sample_id"]
        if (
            anchor["base_sample_id"] != key
            or anchor["a0_jpeg_sha256"] != row["a0_jpeg"]["sha256"]
        ):
            raise ValueError(f"A0 view/anchor order or hash changed for {key}.")
        if [p["physical_index"] for p in anchor["points"]] != list(range(14)):
            raise ValueError(f"Invalid physical anchor inventory for {key}.")
        masks = _read_masks(anchors_path.parent, anchor)
        if unknown := set(patches) - masks.keys():
            raise ValueError(f"Unknown QA patches: {sorted(unknown)}")
        a0 = linear_rgb(views.a0(row)[0], IMAGE_SIZE)
        vendor = None
        vendor_sha = None
        error = None
        path = vendor_dir / (key + suffix)
        try:
            if path.is_symlink() or not path.is_file():
                raise ValueError("Missing or nonregular vendor image.")
            data = path.read_bytes()
            vendor_sha = sha256(data)
            vendor = (
                linear_rgb(data, IMAGE_SIZE)
                if vendor_format == "jpeg"
                else read_linear_exr(path, IMAGE_SIZE)
            )
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            error = str(exc)
        luminance = vendor @ LUMINANCE if vendor is not None else None
        if luminance is not None:
            luminance[~np.isfinite(luminance)] = np.nan
        points = measure_points(
            luminance,
            anchor["points"],
            settings,
            IMAGE_SIZE,
            reference_luminance=a0 @ LUMINANCE,
        )
        results.append(
            {
                "base_sample_id": key,
                "a0_jpeg_sha256": anchor["a0_jpeg_sha256"],
                "vendor_sha256": vendor_sha,
                "image_error": error,
                "geometry": geometry_summary(points),
                "points": points,
                "color": measure_color(
                    a0, vendor, masks, patches, black_level, anchor["rois"]
                )
                if vendor is not None
                else None,
            }
        )
    summary = geometry_summary([point for view in results for point in view["points"]])
    missing_limit = (
        math.floor(summary["a0_anchors"] * MAX_MISSING_FRACTION)
        if max_missing is None
        else max_missing
    )
    bad_images = [
        view["base_sample_id"]
        for view in results
        if view["color"] is None
        or view["color"]["raster_quality"]["whole_frame"]["vendor"]["nonfinite_pixels"]
    ]
    checks = {
        "complete_finite_inventory": not extra and not bad_images,
        "displacement_p95": summary["p95_px512"] is not None
        and summary["p95_px512"] <= max_p95_px,
        "vendor_missing": summary["vendor_missing"] <= missing_limit,
    }
    return {
        "schema": METRIC_SCHEMA,
        "view_manifest_sha256": views.sha,
        "anchors_sha256": sha256(anchors_raw),
        "vendor_format": vendor_format,
        "geometry_rule": {
            "name": GEOMETRY_RULE,
            "search_native_px": SEARCH_PX,
            "stripe_edge_margin_native_px": EDGE_MARGIN_PX,
            "min_correlation": MIN_CORRELATION,
            "min_linear_std": MIN_STD_LINEAR,
            "min_relative_std": MIN_STD_FRACTION,
        },
        "thresholds": {
            "max_p95_px512": max_p95_px,
            "max_vendor_missing": missing_limit,
            "default_max_vendor_missing_fraction": MAX_MISSING_FRACTION,
            "black_level_linear": black_level,
        },
        "checks": checks,
        "passed": all(checks.values()),
        "unexpected_files": extra,
        "invalid_images": bad_images,
        "geometry": summary,
        "views_without_a0_anchors": [
            v["base_sample_id"] for v in results if not v["geometry"]["a0_anchors"]
        ],
        "views": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--view-manifest-sha256", required=True)
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--vendor-dir", type=Path, required=True)
    parser.add_argument(
        "--vendor-format", choices=("jpeg", "linear-exr"), required=True
    )
    parser.add_argument("--max-p95-px", type=float, default=2.0)
    parser.add_argument(
        "--max-missing",
        type=int,
        help="Override the default 5%% of A0 anchors for a diagnostic run.",
    )
    parser.add_argument("--black-level", type=float, default=0.0001)
    parser.add_argument("--patch", action="append")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    views = FrozenViews.read(args.inputs, args.view_manifest_sha256)
    if args.output.resolve().is_relative_to(views.root) or args.output.exists():
        raise ValueError("Use a new QA metrics path outside the frozen inputs.")
    report = evaluate(
        views,
        args.anchors,
        args.vendor_dir,
        vendor_format=args.vendor_format,
        max_p95_px=args.max_p95_px,
        max_missing=args.max_missing,
        black_level=args.black_level,
        patches=args.patch or ["court-000", "court-001", "line_core"],
    )
    print(save_json_atomic(report, args.output))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
