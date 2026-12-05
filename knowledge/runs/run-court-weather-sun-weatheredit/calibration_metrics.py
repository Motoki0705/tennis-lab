"""Measure weather strength from a shared linear background, edit and transmittance."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from qa_metrics import LUMINANCE, _contrast

DISTANCE_BINS_M = (0.0, 5.0, 10.0, 20.0, math.inf)


def _occlusion(t: np.ndarray) -> dict[str, Any]:
    if not t.size:
        return {
            "pixels": 0,
            "attenuation_p50": None,
            "attenuation_p95": None,
            "coverage_02": None,
            "coverage_10": None,
        }
    attenuation: np.ndarray = 1 - t
    return {
        "pixels": int(t.size),
        "attenuation_p50": float(np.median(attenuation)),
        "attenuation_p95": float(np.percentile(attenuation, 95)),
        "coverage_02": float(np.mean(attenuation >= 0.02)),
        "coverage_10": float(np.mean(attenuation >= 0.10)),
    }


def measure_attenuation(
    t: np.ndarray, distance_m: np.ndarray, mask: np.ndarray
) -> dict[str, Any]:
    finite = np.isfinite(distance_m) & mask
    return {
        "court_without_proxy_pixels": int((mask & ~finite).sum()),
        "distance_bins": [
            {
                "min_distance_m": lo,
                "max_distance_m": hi if math.isfinite(hi) else None,
                **_occlusion(t[finite & (distance_m >= lo) & (distance_m < hi)]),
            }
            for lo, hi in zip(DISTANCE_BINS_M[:-1], DISTANCE_BINS_M[1:], strict=True)
        ],
    }


def _surface_contrast(rgb: np.ndarray, mask: np.ndarray) -> float | None:
    if not mask.any():
        return None
    quantiles: np.ndarray = np.asarray(np.percentile(rgb[mask] @ LUMINANCE, [10, 90]))
    low, high = quantiles
    return float((high - low) / (high + low)) if high + low > 0 else None


def _retention(base: float | None, edited: float | None) -> float | None:
    return (
        edited / base
        if base is not None and base > 1e-6 and edited is not None
        else None
    )


def measure_weather(
    a0: np.ndarray,
    edited: np.ndarray,
    transmittance: np.ndarray,
    ray_distance_m: np.ndarray,
    masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Per-camera statistics at native pixels and in display-linear sRGB.

    Distances run to the first static proxy hit, in metres; open rays are +inf.
    Transmittance contains only weather particles in front of that proxy.
    """
    shape = transmittance.shape
    if (
        len(shape) != 2
        or a0.shape != (*shape, 3)
        or edited.shape != a0.shape
        or ray_distance_m.shape != shape
        or any(mask.shape != shape or mask.dtype != bool for mask in masks.values())
        or not np.isfinite(a0).all()
        or not np.isfinite(edited).all()
        or not np.all((transmittance >= 0) & (transmittance <= 1))
        or not np.all(ray_distance_m > 0)
    ):
        raise ValueError(
            "Weather calibration requires matched finite RGB, masks and valid T/depth."
        )
    court = masks["court-000"] | masks["court-001"]
    line = court & masks["line_core"]
    surface = court & ~masks["line_band"]
    near_line = court & masks["court_near_line"]
    a0_surface = _surface_contrast(a0, surface)
    edited_surface = _surface_contrast(edited, surface)
    a0_line = _contrast(a0, line, near_line)["contrast"]
    edited_line = _contrast(edited, line, near_line)["contrast"]
    return {
        "court": _occlusion(transmittance[court]),
        "line": _occlusion(transmittance[line]),
        "distance": measure_attenuation(transmittance, ray_distance_m, court),
        "surface_contrast": {
            "pixels": int(surface.sum()),
            "a0": a0_surface,
            "edited": edited_surface,
            "retention": _retention(a0_surface, edited_surface),
        },
        "line_contrast": {
            "line_pixels": int(line.sum()),
            "surface_pixels": int(near_line.sum()),
            "a0": a0_line,
            "edited": edited_line,
            "retention": _retention(a0_line, edited_line),
        },
    }
