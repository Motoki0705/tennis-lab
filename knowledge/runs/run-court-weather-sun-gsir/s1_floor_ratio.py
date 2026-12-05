"""Compose the B00 GS-IR radiance ratio on the frozen A0 floor."""

from __future__ import annotations

from typing import Any

import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
PBR_LUMINANCE_FLOOR = 0.0031308
RULE_NAME = "gsir_linear_ratio_on_a0_floor_v1"
REGIONS = (
    "outside_projected_floor",
    "no_alpha_supported_depth",
    "gsir_depth_off_floor",
    "no_shadow_coverage",
    "pbr_below_luminance_floor",
    "edited",
)
EDITED = REGIONS.index("edited")


def rgb8_to_linear(rgb: np.ndarray) -> np.ndarray:
    srgb = rgb.astype(np.float32) / 255
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def floor_depth_regions(
    points_nht: np.ndarray,
    support: np.ndarray,
    shadow_coverage: np.ndarray,
    camera: dict[str, Any],
    receiver: dict[str, Any],
) -> np.ndarray:
    """Compare GS-IR camera depth with the aligned A0 floor along each frozen ray."""
    height, width = camera["height"], camera["width"]
    if (
        points_nht.shape != (height, width, 3)
        or support.shape != (height, width)
        or shadow_coverage.shape != (height, width)
        or support.dtype != bool
        or shadow_coverage.dtype != bool
        or not np.isfinite(points_nht[support]).all()
    ):
        raise ValueError(
            "Expected native GS-IR positions and boolean coverage at the frozen camera"
        )
    rotation = np.asarray(camera["R_w2c"], dtype=np.float64)
    translation = np.asarray(camera["t_w2c"], dtype=np.float64)
    intrinsics = np.asarray(camera["K"], dtype=np.float64)
    court_from_nht = np.linalg.inv(
        np.asarray(receiver["nht_from_reference_court"], dtype=np.float64)
    )
    to_court = court_from_nht[:3, :3]
    camera_in_court = (-rotation.T @ translation) @ to_court.T + court_from_nht[:3, 3]
    y, x = np.mgrid[:height, :width]
    pixels = np.stack((x, y, np.ones_like(x)), axis=-1)
    rays_in_court = pixels @ (np.linalg.inv(intrinsics).T @ rotation @ to_court.T)
    ray_height = rays_in_court[..., 2]
    floor_z = np.zeros((height, width), dtype=np.float64)
    np.divide(-camera_in_court[2], ray_height, out=floor_z, where=ray_height != 0)
    floor_xy = camera_in_court[:2] + floor_z[..., None] * rays_in_court[..., :2]
    low, high = np.asarray(receiver["ground_clip_m"])
    in_floor = (floor_z > 0) & ((low <= floor_xy) & (floor_xy <= high)).all(axis=-1)
    gsir_z = points_nht @ rotation[2] + translation[2]
    alpha_supported = in_floor & support & (gsir_z > 0)
    # The existing floor alignment error is in metres perpendicular to the court.
    floor_error_m = np.abs((gsir_z - floor_z) * ray_height)
    aligned = alpha_supported & (floor_error_m <= receiver["ground_alignment_q95_m"])
    regions = np.zeros((height, width), dtype=np.uint8)
    regions[in_floor] = REGIONS.index("no_alpha_supported_depth")
    regions[alpha_supported] = REGIONS.index("gsir_depth_off_floor")
    regions[aligned] = REGIONS.index("no_shadow_coverage")
    regions[aligned & shadow_coverage] = EDITED
    return regions


def compose_linear_ratio(
    a0_rgb8: np.ndarray,
    relit: np.ndarray,
    pbr: np.ndarray,
    floor_regions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the scene-linear luminance ratio to A0's decoded RGB on supported pixels."""
    if (
        a0_rgb8.dtype != np.uint8
        or a0_rgb8.ndim != 3
        or a0_rgb8.shape[-1] != 3
        or a0_rgb8.shape != relit.shape
        or relit.shape != pbr.shape
        or floor_regions.shape != a0_rgb8.shape[:2]
        or not np.isfinite(relit).all()
        or not np.isfinite(pbr).all()
        or (relit < 0).any()
        or (pbr < 0).any()
    ):
        raise ValueError(
            "Expected matching A0, floor and finite nonnegative scene-linear RGB"
        )
    ref_luminance = pbr @ LUMA
    edit = (floor_regions == EDITED) & (ref_luminance >= PBR_LUMINANCE_FLOOR)
    regions = floor_regions.copy()
    regions[(floor_regions == EDITED) & ~edit] = REGIONS.index(
        "pbr_below_luminance_floor"
    )
    gain = np.ones(a0_rgb8.shape[:2], dtype=np.float32)
    np.divide(relit @ LUMA, ref_luminance, out=gain, where=edit)
    rgb = np.clip(rgb8_to_linear(a0_rgb8[edit]) * gain[edit][:, None], 0, 1)
    encoded = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    result = a0_rgb8.copy()
    result[edit] = np.rint(np.clip(encoded, 0, 1) * 255).astype(np.uint8)
    return result, regions, gain
