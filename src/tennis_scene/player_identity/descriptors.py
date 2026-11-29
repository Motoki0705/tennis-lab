"""Compact CPU descriptors shared by the store and fixed-cache adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.player_identity.linking_config import CLIP_CACHED, KPR_PROMPTED
from src.tennis_scene.player_identity_schema import validate_identity_digest


@dataclass(frozen=True)
class ClipAppearance:
    track_ids: NDArray[np.int32]
    camera_ids: tuple[str, ...]
    encoder: str
    feature_identity: str
    embeddings: NDArray[np.float64]  # (P, V, parts, D), one part for CLIP
    visible: NDArray[np.bool_]       # (P, V, parts)
    quality: NDArray[np.float64]    # (P,), mean quality of valid samples

    def __post_init__(self) -> None:
        validate_identity_digest(self.feature_identity, location="appearance.feature_identity")
        if (
            self.track_ids.ndim != 1 or self.track_ids.dtype != np.int32
            or len(np.unique(self.track_ids)) != len(self.track_ids) or not len(self.track_ids)
        ):
            raise ValueError("Appearance requires a nonempty P axis with unique int32 track IDs")
        if not self.camera_ids or not all(self.camera_ids) or len(set(self.camera_ids)) != len(self.camera_ids):
            raise ValueError("Appearance requires unique physical cameras")
        expected = (len(self.track_ids), len(self.camera_ids))
        parts = {CLIP_CACHED: 1, KPR_PROMPTED: 6}.get(self.encoder)
        if (
            self.embeddings.ndim != 4 or self.embeddings.shape[:3] != (*expected, parts)
            or not self.embeddings.shape[-1] or self.embeddings.dtype != np.float64
            or self.visible.shape != self.embeddings.shape[:-1] or self.visible.dtype != np.bool_
            or not np.isfinite(self.embeddings).all()
            or self.quality.shape != expected[:1] or self.quality.dtype != np.float64
            or not ((self.quality >= 0) & (self.quality <= 1)).all()
        ):
            raise ValueError("Invalid appearance descriptors, visibility or quality")
        if (self.embeddings[~self.visible] != 0).any() or not np.allclose(
            np.linalg.norm(self.embeddings[self.visible], axis=-1), 1.0, atol=1e-4,
        ):
            raise ValueError("Appearance descriptors require unit visible parts and masked zeros")

    def take(self, rows: list[int]) -> ClipAppearance:
        return ClipAppearance(
            self.track_ids[rows], self.camera_ids, self.encoder, self.feature_identity,
            self.embeddings[rows], self.visible[rows], self.quality[rows],
        )


def crop_quality(
    height: NDArray[Any], truncated: NDArray[np.bool_], max_iou: NDArray[Any],
    joint_visibility: NDArray[Any], *, sharpness: NDArray[Any] | float = 1.0,
) -> NDArray[np.float32]:
    """Input-only crop quality; callers mask unavailable samples separately."""
    height_factor = np.clip(height / 120.0, 0.15, 1.0)
    border_factor = np.where(truncated, 0.35, 1.0)
    overlap_factor = np.exp(-3.0 * np.clip(max_iou, 0.0, 1.0))
    visibility_factor = 0.30 + 0.70 * np.clip(joint_visibility, 0.0, 1.0)
    return np.clip(height_factor * border_factor * overlap_factor * visibility_factor * sharpness, 0.05, 1.0).astype(np.float32)


def aggregate_samples(
    track_ids: NDArray[np.int32], camera_ids: tuple[str, ...], encoder: str, feature_identity: str,
    embeddings: NDArray[Any], visible: NDArray[np.bool_], weights: NDArray[np.float32],
) -> ClipAppearance:
    """Quality- and visibility-weighted mean over the crop axis K, normalized per part."""
    if (
        embeddings.ndim != 5 or visible.shape != embeddings.shape[:-1] or visible.dtype != np.bool_
        or embeddings.shape[:3] != weights.shape or not np.isfinite(embeddings).all()
        or not ((weights >= 0) & (weights <= 1)).all()
    ):
        raise ValueError("Expected aligned finite P,V,K,part crop features and weights in [0,1]")
    weighted = visible * weights[..., None].astype(np.float64)
    summed = np.einsum("ijkld,ijkl->ijld", embeddings, weighted)
    norms = np.linalg.norm(summed, axis=-1)
    available = norms > 1e-12
    normalized = np.divide(summed, norms[..., None], out=np.zeros_like(summed), where=available[..., None])
    if encoder == KPR_PROMPTED:
        # Retain the float32 rounding of NativeParts used for KPR scoring.
        normalized = normalized.astype(np.float32).astype(np.float64)
    count = (weights > 0).sum(axis=(1, 2))
    quality = weights.sum(axis=(1, 2), dtype=np.float64) / np.maximum(count, 1)
    return ClipAppearance(track_ids, camera_ids, encoder, feature_identity, normalized, available, quality)
