"""Join frozen CLIP-ReID observations to 3D candidates and compare fragment prototypes."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from math import ceil, isfinite
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tasks.person_tracking.features import DEFAULT_CONFIG
from src.tasks.person_tracking.sequence import CLIP_ENCODER
from src.tennis_scene.multiview_pose.schema import FramePoseCandidates
from src.tennis_scene.multiview_tracking.slot_assignment import FragmentLink
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonAppearanceFeaturesOutput,
    appearance_feature_settings,
    require_alignment,
)
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_index import (
    has_scene_index_schema,
    read_component_descriptor,
)
from src.tennis_scene.pipeline.storage.scene_source import scene_source_document

_FEATURES = "person_appearance_features"
_FEATURE_VERSION = 4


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


def join_camera(
    video: SourceVideo,
    detections: PersonDetectionOutput,
    candidates: FramePoseCandidates,
    features: PersonAppearanceFeaturesOutput | None,
    identity: dict[str, Any],
    view: int,
) -> CameraAppearance:
    """Check original DINO rows including frame membership before looking up any vector."""
    rows = require_alignment(
        video, detections, *(() if features is None else (features,))
    )
    if (
        candidates.camera_ids[view] != video.camera_id
        or not np.array_equal(
            candidates.detection_offsets[view], detections.frame_offsets
        )
        or not np.array_equal(rows, np.arange(len(rows)))
    ):
        raise ValueError(
            f"Appearance source rows differ from candidates for {video.camera_id}"
        )
    quality: NDArray[np.float64] = np.zeros(
        len(candidates.source_rows), dtype=np.float64
    )
    if features is None:
        return CameraAppearance(features, quality, identity)
    support = candidates.source_rows[:, view]
    supported = np.flatnonzero(support >= 0)
    valid = supported[features.appearance_valid[support[supported]]]
    feature_rows = support[valid]
    height = np.diff(detections.boxes_xyxy[feature_rows, 1::2], axis=1).ravel()
    joints = candidates.inlier_mask[valid, view]
    error = (candidates.reprojection_px[valid, view] * joints).sum(axis=1) / joints.sum(
        axis=1
    )
    quality[valid] = (
        np.maximum(detections.confidence[feature_rows], 0.01)
        * np.clip(height / 100, 0.05, 1)
        * (0.25 + 0.75 * joints.mean(axis=1))
        * np.exp(-error / 20)
    )
    return CameraAppearance(features, quality, identity)


def read_appearance(
    root: Path,
    source: ClipSource,
    candidates: FramePoseCandidates,
    detections: tuple[PersonDetectionOutput, ...],
    detection_pins: tuple[dict[str, Any], ...],
    *,
    checkpoint_sha256: str,
    expected_pins: dict[str, Any] | None = None,
) -> CandidateAppearance:
    """Load checked v4 artifacts from the clip's original observations store."""
    root = root.resolve()
    index = json.loads((root / "scene.json").read_text())
    source_key = document_digest(scene_source_document(root, source))
    if (
        not has_scene_index_schema(index)
        or index.get("source_sha256") != source_key
        or document_digest(index["source"]) != source_key
    ):
        raise ValueError(
            "Appearance and candidates must have identical clip-source lineage"
        )
    result = []
    models = set()
    for view, (video, det, pin) in enumerate(
        zip(source.videos, detections, detection_pins, strict=True)
    ):
        camera = video.camera_id
        node = f"{_FEATURES}/{camera}"
        ref = index["artifacts"].get(node)
        if expected_pins is not None and ref != expected_pins[camera]:
            raise ValueError(
                f"{node}: current appearance pin differs from the experiment"
            )
        if ref is None:
            result.append(
                join_camera(
                    video, det, candidates, None, {"status": "artifact_absent"}, view
                )
            )
            continue
        desc = read_component_descriptor(root, ref, node=node, source_sha256=source_key)
        settings = desc["identity"]["settings"]
        if (
            (ref["schema"], ref["version"]) != (_FEATURES, _FEATURE_VERSION)
            or desc["status"] != "complete"
            or desc["execution_key"] != ref["execution_key"]
            or desc["dependencies"].get("detections") != pin
            or desc["identity"]["dependencies"].get("detections") != pin
            or settings["assets"]["checkpoint"]["sha256"] != checkpoint_sha256
            or settings["encoder"] != CLIP_ENCODER
        ):
            raise ValueError(
                f"{node}: incompatible source row, checkpoint or artifact identity"
            )
        config = replace(DEFAULT_CONFIG, appearance_batch_size=settings["batch_size"])
        expected_settings = appearance_feature_settings(config)
        if any(settings.get(key) != value for key, value in expected_settings.items()):
            raise ValueError(f"{node}: incompatible crop and preprocessing settings")
        features = ArtifactCodec(PersonAppearanceFeaturesOutput).load(
            desc["payload"], (root / ref["path"]).parent, desc["arrays"]
        )
        if features.preprocessing_identity != document_digest(expected_settings):
            raise ValueError(f"{node}: feature preprocessing digest mismatch")
        models.add((features.encoder_identity, features.preprocessing_identity))
        result.append(
            join_camera(
                video,
                det,
                candidates,
                features,
                {
                    "artifact": ref,
                    "checkpoint_sha256": checkpoint_sha256,
                    "encoder": CLIP_ENCODER,
                    "model": features.encoder_identity,
                    "preprocessing": features.preprocessing_identity,
                },
                view,
            )
        )
    if len(models) > 1:
        raise ValueError(
            "Clip cameras have different CLIP-ReID runtime or preprocessing identities"
        )
    return CandidateAppearance(tuple(result))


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
