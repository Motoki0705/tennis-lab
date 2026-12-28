"""Train-only ankle residuals in the radial and transverse court directions."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from torch import Tensor, nn

from src.tennis_scene.analytics.ingest.input_files import FileRef
from src.utils.geometry.triangulation import PinholeCamera

from ..evaluation.geometry import ankle_xy
from ..evaluation.metrics import correspondence
from ..models.transformer import PlayerSlots

WEIGHTS_SHA = "9d6ab63e74664508dce298071c1873706e587a325bae0d3425b4926a699e6a21"
SEEDS = (0, 1, 2)


class Features(NamedTuple):
    values: np.ndarray
    xy: np.ndarray
    radial: np.ndarray
    transverse: np.ndarray
    seen: np.ndarray  # at least one usable ankle in this slot over the clip


def _interpolate(xy: np.ndarray, seen: np.ndarray) -> None:
    time = np.arange(len(xy))
    for slot, valid in enumerate(seen.T):
        if valid.any():
            for axis in (0, 1):
                xy[:, slot, axis] = np.interp(time, time[valid], xy[valid, slot, axis])


def features(camera: PinholeCamera, joints: np.ndarray) -> Features:
    """83 channels per player-frame. Missing landmarks stay NaN until normalization."""
    uv: np.ndarray = joints[..., :2].astype(float)
    valid: np.ndarray = joints[..., 3].astype(bool)
    # The original recipe rejects directions within 1e-9 of the horizon.
    pixels = uv[:, :, 15:]
    homogeneous = np.concatenate((pixels, np.ones((*pixels.shape[:-1], 1))), -1)
    rays = homogeneous @ np.linalg.inv(camera.intrinsic).T @ camera.rotation
    vertical = rays[..., 2]
    usable = np.abs(vertical) >= 1e-9
    scale = (0.12 - camera.center[2]) / np.where(usable, vertical, 1.0)
    feet = camera.center + scale[..., None] * rays
    ok = usable & (scale > 0) & valid[:, :, 15:]
    seen = ok.any(2)
    center = camera.center
    xy = ankle_xy(feet, ok)
    foot_dist = np.linalg.norm(feet[..., :2] - center[:2], axis=-1)
    index = np.where(ok, foot_dist, np.inf).argmin(2)
    nearest = np.take_along_axis(feet[..., :2], index[..., None, None], 2)[:, :, 0]
    for track in (xy, nearest):
        _interpolate(track, seen)

    delta = xy - center[:2]
    distance = np.linalg.norm(delta, axis=-1, keepdims=True)
    radial = delta / distance.clip(1e-8)
    transverse = np.stack([-radial[..., 1], radial[..., 0]], -1)

    def local(point: np.ndarray) -> np.ndarray:
        offsets: np.ndarray = np.stack(
            [((point - xy) * axis).sum(-1) for axis in (radial, transverse)], -1
        )
        return offsets

    uv = np.where(valid[..., None], uv, np.nan)
    ankles = np.where(ok[..., None], feet[..., :2], np.nan)
    focal = camera.intrinsic[1, 1]
    with warnings.catch_warnings():
        # Completely hidden joints and slots are valid input.
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        foot = np.nanmax(uv[:, :, 15:, 1], 2)
        top = np.nanmin(uv[:, :, :7, 1], 2)
        hip = np.nanmean(uv[:, :, 11:13], 2)
        shoulder = np.nanmean(uv[:, :, 5:7], 2)
        heights = (
            np.stack(
                [foot - top, foot - hip[..., 1], hip[..., 1] - shoulder[..., 1]], -1
            )
            * distance
            / focal
        )
        key = np.concatenate([xy, heights], -1)
        filled = np.nan_to_num(
            np.where(np.isnan(key), np.nanmedian(key, 0, keepdims=True), key)
        )

    relative = (uv - hip[:, :, None]) * (distance[..., None] / focal)
    fields = [
        distance,
        np.arctan2(radial[..., 0], radial[..., 1])[..., None],
        np.full_like(distance, center[2]),
        local(nearest),
        local(ankles[:, :, 0]),
        local(ankles[:, :, 1]),
        heights,
        relative.reshape(len(joints), 4, -1),
        joints[..., 2],
        xy,
    ]
    for sigma in (4, 15):
        smooth = gaussian_filter1d(filled, sigma, axis=0, mode="nearest")
        fields.extend([local(smooth[..., :2]), smooth[..., 2:]])
    for lag in (5, -5, 10, -10):
        fields.append(local(xy[np.clip(np.arange(len(xy)) - lag, 0, len(xy) - 1)]))
    return Features(np.concatenate(fields, -1), xy, radial, transverse, seen.any(0))


def network() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(83, 256),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(256, 256),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(256, 2),
    )


def normalize(values: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> Tensor:
    x = np.nan_to_num(np.clip((values - mu) / sd, -6, 6))
    return torch.from_numpy(x.astype(np.float32))


class AnkleModel:
    def __init__(self, path: Path):
        data = torch.load(
            FileRef(path, WEIGHTS_SHA).verify(), map_location="cpu", weights_only=True
        )
        self.mu, self.sd = data["mu"].numpy(), data["sd"].numpy()
        with torch.random.fork_rng(devices=[]):
            self.models = [network().eval().requires_grad_(False) for _ in SEEDS]
        for model, state in zip(self.models, data["nets"], strict=True):
            model.load_state_dict(state)

    def estimate(
        self,
        camera: PinholeCamera,
        joints: np.ndarray,
        reference: np.ndarray,
        slots: PlayerSlots | None = None,
    ) -> np.ndarray:
        f = features(camera, joints)
        x = normalize(f.values, self.mu, self.sd)
        y = np.mean([model(x).numpy() for model in self.models], axis=0)
        xy = f.xy + y[..., :1] * f.radial + y[..., 1:] * f.transverse
        present = None if slots is None else np.array(slots)
        everywhere: np.ndarray = np.ones(xy.shape[:2], bool)
        order, _ = correspondence(xy, reference, everywhere, present)
        smooth = gaussian_filter1d(xy[:, order], 4, axis=0)
        result: np.ndarray = np.where(f.seen[order][None, :, None], smooth, reference)
        return result
