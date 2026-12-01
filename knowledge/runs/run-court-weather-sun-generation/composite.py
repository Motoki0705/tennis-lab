"""CPU weather layers in a declared RGB encoding and common camera-Z units."""

from __future__ import annotations

from enum import StrEnum

import numpy as np


class ColorSpace(StrEnum):
    SRGB = "srgb"
    LINEAR_SRGB = "linear-srgb"


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    linear: np.ndarray = np.where(
        rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4
    )
    return linear


def linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    encoded: np.ndarray = np.where(
        rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055
    )
    return encoded


def _convert(rgb: np.ndarray, source: ColorSpace, target: ColorSpace) -> np.ndarray:
    if source == target:
        return rgb
    if source == ColorSpace.SRGB:
        return srgb_to_linear(rgb)
    return linear_to_srgb(rgb)


def _validate_layer(premultiplied: np.ndarray, transmittance: np.ndarray) -> None:
    if premultiplied.shape != (*transmittance.shape, 3):
        raise ValueError("Expected aligned premultiplied RGB and transmittance.")
    if (
        not np.isfinite(premultiplied).all()
        or np.any(premultiplied < 0)
        or not np.isfinite(transmittance).all()
        or np.any((transmittance < 0) | (transmittance > 1))
        or np.any((transmittance == 1) & np.any(premultiplied != 0, axis=-1))
    ):
        raise ValueError("Invalid premultiplied weather layer.")


def visible_weather(
    layer_rgb: np.ndarray,
    layer_t: np.ndarray,
    layer_camera_z: np.ndarray,
    proxy_camera_z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate front-to-back layers of shape (L, H, W[, 3]).

    Proxy hits have positive finite camera Z. +inf denotes a known open ray.
    Unknown proxy depth is an error. Particle Z is required at active samples.
    Use the same units and sampling grid for the layers and proxy.
    """
    layer_rgb = np.asarray(layer_rgb)
    layer_t = np.asarray(layer_t)
    layer_camera_z = np.asarray(layer_camera_z)
    proxy_camera_z = np.asarray(proxy_camera_z)
    _validate_layer(layer_rgb, layer_t)
    if (
        layer_t.ndim != 3
        or layer_camera_z.shape != layer_t.shape
        or proxy_camera_z.shape != layer_t.shape[1:]
    ):
        raise ValueError("Expected a per-sample camera-Z proxy and weather stack.")
    if not np.all(proxy_camera_z > 0):
        raise ValueError("Proxy Z must be a positive hit or +inf for an open ray.")
    active = layer_t < 1
    if np.any(active & (~np.isfinite(layer_camera_z) | (layer_camera_z <= 0))):
        raise ValueError("Active weather must have positive finite camera Z.")

    depth = np.where(active, layer_camera_z, np.inf)
    indices = np.argsort(depth, axis=0, kind="stable")
    depth = np.take_along_axis(depth, indices, axis=0)
    ordered_t = np.take_along_axis(layer_t, indices, axis=0)
    ordered_rgb = np.take_along_axis(layer_rgb, indices[..., None], axis=0)
    dtype = np.result_type(layer_rgb, layer_t, np.float32)
    rgb = np.zeros((*proxy_camera_z.shape, 3), dtype=dtype)
    transmittance = np.ones(proxy_camera_z.shape, dtype=dtype)
    for z, color, t in zip(depth, ordered_rgb, ordered_t, strict=True):
        visible = z < proxy_camera_z
        rgb += (transmittance * visible)[..., None] * color
        transmittance *= np.where(visible, t, 1)
    return rgb, transmittance


def composite_weather(
    background: np.ndarray,
    premultiplied: np.ndarray,
    transmittance: np.ndarray,
    *,
    background_space: ColorSpace,
    working_space: ColorSpace,
    output_space: ColorSpace,
) -> np.ndarray:
    """Compose P_w + T_w * background in the declared working space.

    Premultiplied RGB is already in working_space. Conversion is applied to
    the straight background and the finished RGB. Linear values may exceed 1.
    """
    background_space = ColorSpace(background_space)
    working_space = ColorSpace(working_space)
    output_space = ColorSpace(output_space)
    background = np.asarray(background)
    premultiplied = np.asarray(premultiplied)
    transmittance = np.asarray(transmittance)
    _validate_layer(premultiplied, transmittance)
    if (
        transmittance.ndim != 2
        or background.shape != premultiplied.shape
        or not np.isfinite(background).all()
        or np.any(background < 0)
        or (background_space == ColorSpace.SRGB and np.any(background > 1))
    ):
        raise ValueError("Invalid background RGB for the declared color space.")
    if working_space == ColorSpace.SRGB and np.any(
        premultiplied > (1 - transmittance[..., None]) + 1e-6
    ):
        raise ValueError("Encoded weather must be premultiplied normalized RGB.")

    working = _convert(background, background_space, working_space)
    mixed = premultiplied + transmittance[..., None] * working
    rgb = _convert(mixed, working_space, output_space)
    if background_space == output_space:
        rgb = np.where(transmittance[..., None] == 1, background, rgb)
    return rgb
