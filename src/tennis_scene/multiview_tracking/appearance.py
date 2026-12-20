"""Join frozen CLIP-ReID observations to 3D candidates and compare fragment prototypes."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from math import ceil, isfinite
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.multiview_pose.schema import FramePoseCandidates
from src.tennis_scene.multiview_tracking.slot_assignment import FragmentLink
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonAppearanceFeaturesOutput,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest


@dataclass(frozen=True)
class CameraAppearance:
    features: PersonAppearanceFeaturesOutput | None
    quality: NDArray[
        np.float64
    ]  # one weight per flat candidate, zero without a feature
    identity: dict[str, Any]


@dataclass(frozen=True)
class CandidateAppearance:
    """Visual evidence for candidate support rows in the source's camera order."""

    views: tuple[CameraAppearance, ...]

    def diagnostics(self, candidates: FramePoseCandidates) -> dict[str, Any]:
        counts = []
        for camera, rows, view in zip(
            candidates.camera_ids, candidates.source_rows.T, self.views, strict=True
        ):
            supported = int((rows >= 0).sum())
            valid = int((view.quality > 0).sum())
            counts.append(
                {
                    "camera_id": camera,
                    "supported": supported,
                    "valid": valid,
                    "artifact_absent": supported if view.features is None else 0,
                    "masked_source_crop": supported - valid
                    if view.features is not None
                    else 0,
                }
            )
        return {
            "identity": document_digest([view.identity for view in self.views]),
            "inputs": [view.identity for view in self.views],
            "views": counts,
        }


@dataclass(frozen=True)
class PoolingConfig:
    max_crops_per_camera: int = 12
    min_interval_seconds: float = 0.10

    def __post_init__(self) -> None:
        if (
            self.max_crops_per_camera < 1
            or not isfinite(self.min_interval_seconds)
            or self.min_interval_seconds <= 0
        ):
            raise ValueError(
                "Appearance pooling requires a positive cap and sampling interval"
            )


@dataclass(frozen=True)
class Calibration:
    """Logistic LLR slopes and intercepts for same- and different-camera cosine."""

    same_camera: tuple[float, float]
    different_camera: tuple[float, float]
    weight: float
    max_log_likelihood_ratio: float = 4.0

    def __post_init__(self) -> None:
        if (
            not all(
                isfinite(x)
                for x in (
                    *self.same_camera,
                    *self.different_camera,
                    self.weight,
                    self.max_log_likelihood_ratio,
                )
            )
            or min(self.same_camera[0], self.different_camera[0], self.weight) < 0
            or self.max_log_likelihood_ratio <= 0
        ):
            raise ValueError("Invalid appearance calibration parameters")


@dataclass(frozen=True)
class Prototype:
    unit: NDArray[np.float64]
    weight: float
    count: int


Prototypes = tuple[Prototype | None, ...]


def pool(
    indices: NDArray[np.int64],
    candidates: FramePoseCandidates,
    appearance: CandidateAppearance,
    frames: NDArray[np.int64],
    fps: float,
    config: PoolingConfig,
) -> Prototypes:
    interval = ceil(config.min_interval_seconds * fps)
    prototypes: list[Prototype | None] = []
    for v, view in enumerate(appearance.views):
        valid = indices[view.quality[indices] > 0]
        if view.features is None or not len(valid):
            prototypes.append(None)
            continue
        # Use the highest quality sample per clip-time bin. Thin those samples by
        # time before pooling so long tracklets cannot dominate by count alone.
        frame_bin = frames[valid] // interval
        order = np.lexsort((valid, -view.quality[valid], frame_bin))
        sorted_bins = frame_bin[order]
        unique_bins = np.r_[True, np.diff(sorted_bins) != 0]
        picked = valid[order[unique_bins]]
        if len(picked) > config.max_crops_per_camera:
            picked = picked[
                np.linspace(
                    0, len(picked) - 1, config.max_crops_per_camera, dtype=np.int64
                )
            ]
        quality = view.quality[picked]
        embedding = view.features.embeddings[candidates.source_rows[picked, v]]
        pooled = np.average(embedding.astype(np.float64), axis=0, weights=quality)
        norm = np.linalg.norm(pooled)
        if norm < 1e-12:
            prototypes.append(None)
        else:
            prototypes.append(
                Prototype(pooled / norm, float(quality.mean()), len(picked))
            )
    return tuple(prototypes)


def similarities(
    before: Prototypes,
    after: Prototypes,
) -> list[tuple[bool, float, float]]:
    return [
        (
            a == b,
            float(np.clip(left.unit @ right.unit, -1.0, 1.0)),
            min(left.weight, right.weight),
        )
        for a, left in enumerate(before)
        if left is not None
        for b, right in enumerate(after)
        if right is not None
    ]


def score_links(
    links: tuple[FragmentLink, ...],
    prototypes: dict[int, Prototypes],
    calibration: Calibration,
) -> tuple[list[FragmentLink], dict[str, Any]]:
    scored = []
    counts = dict.fromkeys(
        (
            "applied",
            "missing_prototype",
            "internal_split",
            "same_camera_pairs",
            "different_camera_pairs",
        ),
        0,
    )
    for link in links:
        if link.split_continuation:
            # Artificial boundaries preserve the original path objective.
            counts["internal_split"] += 1
            scored.append(link)
            continue
        pairs = similarities(prototypes[link.before], prototypes[link.after])
        if not pairs:
            counts["missing_prototype"] += 1
            scored.append(link)
            continue
        llr = []
        weights = []
        for same, cosine, quality in pairs:
            slope, intercept = (
                calibration.same_camera if same else calibration.different_camera
            )
            counts["same_camera_pairs" if same else "different_camera_pairs"] += 1
            llr.append(slope * cosine + intercept)
            weights.append(quality)
        ratio = float(np.average(llr, weights=weights))
        bound = calibration.max_log_likelihood_ratio
        cost = -calibration.weight * float(np.clip(ratio / bound, -1, 1))
        counts["applied"] += 1
        scored.append(replace(link, appearance_cost=cost))
    return scored, {**counts, "calibration": asdict(calibration)}
