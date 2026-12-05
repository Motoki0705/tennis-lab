"""Locate each A0 court intersection by matching its two painted stripes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np
from qa_anchors import FitSettings, LocalLine, fit_intersection

GEOMETRY_RULE = "a0_court_stripes_v2"
SEARCH_PX = 9
MIN_CORRELATION = 0.55
MIN_STD_FRACTION = 0.20
MIN_STD_LINEAR = 0.006
EDGE_MARGIN_PX = 2
MAX_MISSING_FRACTION = 0.05


@dataclass(frozen=True)
class IntersectionTemplate:
    xy: np.ndarray
    bounds: tuple[int, int, int, int]
    luminance: np.ndarray
    masks: tuple[np.ndarray, np.ndarray]
    minimum_std: tuple[float, float]
    reference_offset: np.ndarray


def _subpixel(values: np.ndarray) -> float:
    left, center, right = values
    curvature = float(left - 2 * center + right)
    if curvature >= -1e-8 or not np.isfinite(values).all():
        return 0.0
    return float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5))


def _locate(
    image: np.ndarray, template: IntersectionTemplate
) -> tuple[np.ndarray | None, str | None]:
    x0, y0, x1, y1 = template.bounds
    r = SEARCH_PX
    crop = np.ascontiguousarray(
        image[y0 - r : y1 + r, x0 - r : x1 + r], dtype=np.float32
    )
    if not np.isfinite(crop).all():
        return None, "edge_nonfinite_search"
    scores = []
    for index, (mask, minimum) in enumerate(
        zip(template.masks, template.minimum_std, strict=True), 1
    ):
        weights = mask.astype(np.float32) / np.float32(np.count_nonzero(mask))
        mean = cv2.matchTemplate(crop, weights, cv2.TM_CCORR)
        variance = cv2.matchTemplate(crop * crop, weights, cv2.TM_CCORR) - mean**2
        energetic = variance >= minimum**2
        if not energetic.any():
            return None, f"edge_low_contrast_line_{index}"
        score = cv2.matchTemplate(
            crop, template.luminance, cv2.TM_CCOEFF_NORMED, mask=mask
        )
        score = np.where(energetic & np.isfinite(score), score, -1.0)
        if score.max() < MIN_CORRELATION:
            return None, f"line_fit_low_correlation_line_{index}"
        scores.append(score)
    joint = (scores[0] + scores[1]) / 2
    accepted = (scores[0] >= MIN_CORRELATION) & (scores[1] >= MIN_CORRELATION)
    if not accepted.any():
        return None, "intersection_stripes_disagree"
    y, x = np.unravel_index(np.argmax(np.where(accepted, joint, -np.inf)), joint.shape)
    if x in (0, 2 * r) or y in (0, 2 * r):
        return None, "intersection_outside_search"
    shift = np.array(
        [
            x - r + _subpixel(joint[y, x - 1 : x + 2]),
            y - r + _subpixel(joint[y - 1 : y + 2, x]),
        ]
    )
    return shift, None


def prepare_intersection(
    a0: np.ndarray, point: dict[str, Any], settings: FitSettings
) -> tuple[IntersectionTemplate | None, str | None]:
    """Build a template only from the two actual A0 stripes and their shoulders."""
    lines = [LocalLine(**item) for item in point["lines"]]
    xy, reason, stripes = fit_intersection(a0, point["projected_xy"], lines, settings)
    if xy is None:
        return None, f"a0_template_{reason}"
    if len(stripes) != 2:
        return None, "a0_template_intersection_line_count"
    if np.linalg.norm(np.subtract(xy, point["a0_xy"])) > 0.05:
        return None, "a0_template_intersection_mismatch"
    polygons = [s.polygon(np.asarray(point["projected_xy"])) for s in stripes]
    joined = np.concatenate(polygons)
    height, width = a0.shape
    margin = EDGE_MARGIN_PX + 1
    lo = np.maximum(np.floor(joined.min(axis=0)).astype(int) - margin, SEARCH_PX)
    hi = np.minimum(
        np.ceil(joined.max(axis=0)).astype(int) + margin + 1,
        (width - SEARCH_PX, height - SEARCH_PX),
    )
    x0, y0 = (int(x) for x in lo)
    x1, y1 = (int(x) for x in hi)
    if min(x1 - x0, y1 - y0) < 5:
        return None, "a0_template_edge_support_at_border"
    reference = np.ascontiguousarray(a0[y0:y1, x0:x1], dtype=np.float32)
    if not np.isfinite(reference).all():
        return None, "a0_template_edge_nonfinite"
    masks = []
    limits = []
    kernel = np.ones((2 * EDGE_MARGIN_PX + 1, 2 * EDGE_MARGIN_PX + 1), dtype=np.uint8)
    for index, polygon in enumerate(polygons, 1):
        mask: np.ndarray = np.zeros(reference.shape, dtype=np.uint8)
        cv2.fillConvexPoly(
            mask, np.rint(16 * (polygon - lo)).astype(np.int32), 1, shift=4
        )
        mask = cv2.dilate(mask, kernel)
        values = reference[mask > 0]
        if values.size < 16 or np.std(values) < MIN_STD_LINEAR:
            return None, f"a0_template_edge_support_line_{index}"
        masks.append(mask)
        limits.append(max(MIN_STD_LINEAR, MIN_STD_FRACTION * float(np.std(values))))
    template = IntersectionTemplate(
        np.asarray(point["a0_xy"]),
        (x0, y0, x1, y1),
        reference,
        (masks[0], masks[1]),
        (limits[0], limits[1]),
        np.zeros(2),
    )
    offset, reason = _locate(a0, template)
    if offset is None:
        return None, f"a0_template_{reason}"
    return replace(template, reference_offset=offset), None


def match_intersection(
    image: np.ndarray, template: IntersectionTemplate
) -> tuple[list[float] | None, str | None]:
    shift, reason = _locate(image, template)
    if shift is None:
        return None, reason
    shift = shift - template.reference_offset
    if np.linalg.norm(shift) > SEARCH_PX:
        return None, "intersection_outside_search"
    location = template.xy + shift
    height, width = image.shape
    if not (0 <= location[0] < width and 0 <= location[1] < height):
        return None, "accept_out_of_frame"
    return [float(location[0]), float(location[1])], None
