"""Align A0 depth to the frozen floor and composite the GS-IR irradiance ratio."""

from __future__ import annotations

from typing import Any

import numpy as np
from s1_floor_ratio import EDITED, compose_linear_ratio

RULE = "gsir_diffuse_irradiance_on_a0_floor_v1"
REGIONS = (
    "outside_projected_floor",
    "no_nht_depth",
    "nht_depth_off_floor",
    "no_shadow_coverage",
    "capture_below_luminance_floor",
    "edited",
    "outside_ao_volume",
)


def floor_receivers(
    depth: np.ndarray,
    camera: dict[str, Any],
    receiver: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ordered, visible NHT-space floor intersections and a disjoint mask."""
    height, width = camera["height"], camera["width"]
    if (
        depth.shape != (height, width, 1)
        or depth.dtype != np.float32
        or not np.isfinite(depth).all()
    ):
        raise ValueError("Expected finite, native float32 NHT camera z")
    z = depth[..., 0]
    intrinsics = np.asarray(camera["K"])
    rotation = np.asarray(camera["R_w2c"])
    center = -rotation.T @ np.asarray(camera["t_w2c"])
    nht_from_court = np.asarray(receiver["nht_from_reference_court"])
    court_from_nht = np.linalg.inv(nht_from_court)
    camera_court = center @ court_from_nht[:3, :3].T + court_from_nht[:3, 3]
    y, x = np.mgrid[:height, :width]
    # The pinned NHT rasterizer casts through (column + 0.5, row + 0.5).
    pixels = np.stack((x + 0.5, y + 0.5, np.ones_like(x)), axis=-1)
    rays = pixels @ (np.linalg.inv(intrinsics).T @ rotation @ court_from_nht[:3, :3].T)
    ray_height = rays[..., 2]
    floor_z = np.zeros((height, width))
    np.divide(-camera_court[2], ray_height, out=floor_z, where=ray_height != 0)
    floor_xy = camera_court[:2] + floor_z[..., None] * rays[..., :2]
    low, high = np.asarray(receiver["ground_clip_m"])
    in_floor = (floor_z > 0) & ((low <= floor_xy) & (floor_xy <= high)).all(-1)
    has_depth = in_floor & (z > 0)
    depth_error_m = np.abs((z - floor_z) * ray_height)
    valid = has_depth & (depth_error_m <= receiver["ground_alignment_q95_m"])
    regions = np.zeros((height, width), dtype=np.uint8)
    regions[in_floor] = REGIONS.index("no_nht_depth")
    regions[has_depth] = REGIONS.index("nht_depth_off_floor")
    regions[valid] = EDITED
    # x is on the plane. The NHT depth above only controls membership.
    points = floor_xy[valid] @ nht_from_court[:3, :2].T + nht_from_court[:3, 3]
    return points.astype(np.float32), regions


def apply_floor_irradiance(
    a0: np.ndarray,
    regions: np.ndarray,
    irradiance: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = regions == EDITED
    n = np.count_nonzero(valid)
    capture, relit = irradiance["capture"], irradiance["relit"]
    ao, shadow = irradiance["ambient_coverage"], irradiance["shadow_coverage"]
    if (
        capture.shape != (n, 3)
        or relit.shape != (n, 3)
        or ao.shape != (n,)
        or shadow.shape != (n,)
        or ao.dtype != bool
        or shadow.dtype != bool
    ):
        raise ValueError(
            "Irradiance results do not match the ordered A0 floor receivers"
        )
    subregions = np.full((1, n), EDITED, dtype=np.uint8)
    subregions[0, ~ao] = REGIONS.index("outside_ao_volume")
    subregions[0, ao & ~shadow] = REGIONS.index("no_shadow_coverage")
    rgb, subregions, gain = compose_linear_ratio(
        a0[valid][None], relit[None], capture[None], subregions
    )
    output = a0.copy()
    output[valid] = rgb[0]
    reasons = regions.copy()
    reasons[valid] = subregions[0]
    return output, reasons, gain[0, subregions[0] == EDITED]
