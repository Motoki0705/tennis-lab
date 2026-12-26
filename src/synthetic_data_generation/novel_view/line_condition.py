"""Project the requested court from known cameras, independently of RGB and labels."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional as F

from src.utils.schema.court import (
    COURT_SKELETON,
    STANDARD_COURT_CONFIG,
    court_keypoints_3d,
)

from .camera_weights import BLOCKS

Array: TypeAlias = NDArray[np.float64]
PATCH = 8
CHANNELS = PATCH**2
RAYS = 6
# A smooth hint in pixel units, not the mask used to evaluate physical line width.
SIGMA = 1.25


def clip_segment(a: Array, b: Array, hw: tuple[int, int]) -> tuple[Array, Array] | None:
    """Clip in homogeneous coordinates before dividing by camera depth."""
    h, w = hw
    lo, hi = 0.0, 1.0
    x, y, z = np.stack((a, b)).T
    for p, q in (z - 1e-6, x, w * z - x, y, h * z - y):
        if p < 0 and q < 0:
            return None
        if p < 0:
            lo = max(lo, float(p / (p - q)))
        if q < 0:
            hi = min(hi, float(p / (p - q)))
    if lo >= hi:
        return None
    u = a + lo * (b - a)
    v = a + hi * (b - a)
    return u[:2] / u[2], v[:2] / v[2]


def line_map(
    pose: Array, k: Array, scene_from_court: Array, hw: tuple[int, int]
) -> Tensor:
    """Use only the target camera and the reference court's rigid transform."""
    h, w = hw
    if h % PATCH or w % PATCH or min(hw) <= 0:
        raise ValueError("Invalid latent grid size")
    for frame in (pose, scene_from_court):
        rotation = frame[:3, :3]
        if (
            frame.shape != (4, 4)
            or not np.isfinite(frame).all()
            or not np.allclose(frame[3], [0, 0, 0, 1])
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or np.linalg.det(rotation) <= 0
        ):
            raise ValueError("Invalid pose or court frame")
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or not np.allclose(k[2], [0, 0, 1])
        or min(k[0, 0], k[1, 1]) <= 0
    ):
        raise ValueError("Invalid camera intrinsics")
    points = court_keypoints_3d(STANDARD_COURT_CONFIG)[:14].numpy().astype(float)
    camera_from_court = np.linalg.solve(pose, scene_from_court)
    xyz = points @ camera_from_court[:3, :3].T + camera_from_court[:3, 3]
    homogeneous = xyz @ k.T
    # Pixel centres are at i + 0.5 in the exported camera convention.
    output: NDArray[np.float32] = np.zeros((h, w), dtype=np.float32)
    for i, j in COURT_SKELETON:
        if max(i, j) >= 14:
            continue
        segment = clip_segment(homogeneous[i], homogeneous[j], hw)
        if segment is None:
            continue
        a, b = segment
        delta = b - a
        length2 = delta @ delta
        if length2 < 1e-10:
            continue
        left, top = np.maximum(np.floor(np.minimum(a, b) - 4 * SIGMA).astype(int), 0)
        right, bottom = np.minimum(
            np.ceil(np.maximum(a, b) + 4 * SIGMA).astype(int), [w, h]
        )
        y, x = np.ogrid[top:bottom, left:right]
        dx, dy = x + 0.5 - a[0], y + 0.5 - a[1]
        t = np.clip((dx * delta[0] + dy * delta[1]) / length2, 0, 1)
        square = (dx - t * delta[0]) ** 2 + (dy - t * delta[1]) ** 2
        region = output[top:bottom, left:right]
        np.maximum(region, np.exp(-0.5 * square / SIGMA**2), out=region)
    if not np.any(output > 0.5):
        raise ValueError("No projected court lines in front of the camera")
    return torch.from_numpy(output)


def packed_lines(folder: Path, frames: dict[str, Any], hw: tuple[int, int]) -> Tensor:
    data = (folder / "scene.json").read_bytes()
    entry = frames[folder.name]
    if (
        set(entry) != {"scene_sha256", "scene_from_court"}
        or hashlib.sha256(data).hexdigest() != entry["scene_sha256"]
    ):
        raise ValueError("Reference court frame does not match camera")
    (target,) = json.loads(data)["targets"]
    width, height = target["size"]
    k = np.asarray(target["K"], dtype=float)
    k[:2] *= np.array([hw[1] / width, hw[0] / height])[:, None]
    hint = line_map(
        np.asarray(target["c2w"], dtype=float),
        k,
        np.asarray(entry["scene_from_court"], dtype=float).reshape(4, 4),
        hw,
    )
    return F.pixel_unshuffle(hint[None, None], PATCH)


def attach_lines(rays: Tensor, packed: Tensor) -> Tensor:
    """The observed slot receives no hint. All target slots use one camera."""
    if (
        rays.ndim != 4
        or rays.shape[0] < 2
        or rays.shape[1] != RAYS
        or packed.shape != (1, CHANNELS, *rays.shape[-2:])
    ):
        raise ValueError("Line condition does not match SEVA ray grid")
    hint = packed.to(rays)
    out = rays.new_zeros(len(rays), RAYS + CHANNELS, *rays.shape[-2:])
    out[:, :RAYS] = rays
    out[1:, RAYS:] = hint
    return out


def _rays_only(
    module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    dense = kwargs["dense_emb"]
    if dense.shape[1] != RAYS + CHANNELS:
        raise ValueError("Expected explicit line condition")
    return args, {**kwargs, "dense_emb": dense[:, :RAYS]}


def enable_lines(net: Any) -> None:
    """Preserve the published state and zero-initialize only the new input channels."""
    if len(net.output_blocks) != BLOCKS[-1] + 1:
        raise ValueError("Unexpected SEVA decoder")
    layers = [net.output_blocks[i][0].dense_emb_layers[0] for i in BLOCKS]
    if any(
        not isinstance(m, nn.Conv2d)
        or m.in_channels != RAYS
        or m.kernel_size != (1, 1)
        or m.groups != 1
        for m in layers
    ):
        raise ValueError("Unexpected dense camera projection")
    for m in layers:
        m.weight = nn.Parameter(
            F.pad(m.weight.detach(), (0, 0, 0, 0, 0, CHANNELS)),
            requires_grad=m.weight.requires_grad,
        )
        m.in_channels = RAYS + CHANNELS
    # Upstream forwards the same dense_emb keyword to all of these blocks.
    # Leave the frozen blocks' input unchanged and the original state names intact.
    for block in (*net.input_blocks, net.middle_block, *net.output_blocks[: BLOCKS[0]]):
        block.register_forward_pre_hook(_rays_only, with_kwargs=True)
