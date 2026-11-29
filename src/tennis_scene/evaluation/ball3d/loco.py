"""Four-camera evaluation with an explicit retained-view method boundary."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.ground_truth import ReferenceIdentity
from src.tennis_scene.pipeline.components.ball.ball_evidence import BallHeatmapEvidence
from src.tennis_scene.pipeline.components.ball.ball_reconstruction import (
    reconstruct_ball,
    single_ball_observations,
)
from src.tennis_scene.pipeline.observation_types import ObjectObservations
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.utils.geometry.triangulation import PinholeCamera

from .contracts import Ball3DResult, readonly_arrays
from .storage import load_typed, save_typed

EVIDENCE_SCHEMA = "tennis_lab_ball_loco_model_evidence.v1"
VIEW_SCHEMA = "tennis_lab_ball_loco_camera_evidence.v1"
RUN_SCHEMA = "tennis_lab_ball_loco_run.v1"


def _require_sha256(*values: str) -> None:
    if any(not re.fullmatch(r"[a-f0-9]{64}", value) for value in values):
        raise ValueError("Expected a full SHA-256 digest")


def inside_image(
    uv_px: NDArray[np.floating], size_wh: tuple[int, int]
) -> NDArray[np.bool_]:
    return ((uv_px >= 0) & (uv_px < size_wh)).all(axis=-1)


@dataclass(frozen=True)
class FixedCourtGeometry:
    """Verified court calibration with a side decision from player tracks only."""

    identity: ReferenceIdentity
    local_cameras: tuple[PinholeCamera, ...]
    reference_camera: str
    view_half_turns: tuple[bool, ...]
    court_sha256: str
    drift_sha256: str
    calibration_sha256: str
    player_side_sha256: str

    def __post_init__(self) -> None:
        ids = self.identity.camera_ids
        if (
            len(ids) != 4
            or tuple(c.camera_id for c in self.local_cameras) != ids
            or self.reference_camera not in ids
            or len(self.view_half_turns) != 4
            or any(type(turn) is not bool for turn in self.view_half_turns)
            or self.view_half_turns[ids.index(self.reference_camera)]
        ):
            raise ValueError(
                "Fixed geometry requires four calibrated cameras and a court side"
            )
        _require_sha256(
            self.court_sha256,
            self.drift_sha256,
            self.calibration_sha256,
            self.player_side_sha256,
        )
        readonly_arrays(self)

    @property
    def cameras(self) -> tuple[PinholeCamera, ...]:
        return tuple(
            camera.half_turned(turn)
            for camera, turn in zip(
                self.local_cameras, self.view_half_turns, strict=True
            )
        )

    @property
    def sha256(self) -> str:
        digest: str = document_digest(self)
        return digest


@dataclass(frozen=True)
class BallCandidatePool:
    """Native-pixel oracle candidates, slot 0 reserved for the shared argmax."""

    uv_px: NDArray[np.float32]  # (T,K,2)
    available: NDArray[np.bool_]  # (T,K), before the detector score threshold
    eligible: NDArray[np.bool_]  # (T,K), after the same threshold
    scores: NDArray[np.float32] | None = None

    def __post_init__(self) -> None:
        if (
            self.uv_px.ndim != 3
            or self.uv_px.shape[-1] != 2
            or not 1 <= self.uv_px.shape[1] <= 8
            or self.uv_px.dtype != np.float32
            or not np.isfinite(self.uv_px).all()
            or self.available.dtype != bool
            or self.eligible.dtype != bool
            or self.available.shape != self.uv_px.shape[:2]
            or self.eligible.shape != self.available.shape
            or np.any(self.eligible & ~self.available)
            or np.any(self.available[:, 1:] & ~self.available[:, :-1])
            or np.any(self.uv_px[~self.available] != 0)
        ):
            raise ValueError("Invalid candidate pixels or availability/threshold masks")
        scores = self.scores
        if scores is not None and (
            scores.shape != self.available.shape
            or scores.dtype != np.float32
            or not np.isfinite(scores).all()
            or np.any((scores < 0) | (scores > 1))
            or np.any(scores[~self.available] != 0)
        ):
            raise ValueError("Candidate scores must preserve the valid native peaks")
        readonly_arrays(self)


@dataclass(frozen=True)
class ModelBallView:
    """Camera-local detector input. Validity of raw top-1 is post-score threshold."""

    camera_id: str
    raw_uv_px: NDArray[np.float32]
    raw_valid: NDArray[np.bool_]
    raw_confidence: NDArray[np.float32]
    candidates: BallCandidatePool | None = None
    heatmaps: BallHeatmapEvidence | None = None
    timestamps_seconds: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        _validate_points(self.raw_uv_px, self.raw_valid, self.raw_confidence)
        if self.candidates is not None:
            pool = self.candidates
            if (
                not np.array_equal(pool.eligible[:, 0], self.raw_valid)
                or np.any(pool.eligible & ~self.raw_valid[:, None])
                or not np.array_equal(
                    pool.uv_px[self.raw_valid, 0], self.raw_uv_px[self.raw_valid]
                )
            ):
                raise ValueError(
                    "Candidate slot 0 must agree with thresholded raw argmax"
                )
            if pool.scores is not None and not np.array_equal(
                pool.scores[self.raw_valid, 0], self.raw_confidence[self.raw_valid]
            ):
                raise ValueError("Candidate slot 0 must retain the raw argmax score")
        if self.timestamps_seconds is not None:
            times = self.timestamps_seconds
            if (
                times.shape != self.raw_valid.shape
                or times.dtype != np.float64
                or not np.isfinite(times).all()
                or not np.all(np.diff(times) > 0)
            ):
                raise ValueError(
                    "Timestamps must be finite and increasing on the source timeline"
                )
        readonly_arrays(self)

    def validate_for(self, identity: ReferenceIdentity, camera_id: str) -> None:
        if (
            self.camera_id != camera_id
            or len(self.raw_valid) != identity.num_frames
            or not inside_image(
                self.raw_uv_px[self.raw_valid], identity.source_size_wh
            ).all()
        ):
            raise ValueError("Raw detector camera/frame/image axes disagree")
        if (
            self.candidates is not None
            and not inside_image(
                self.candidates.uv_px[self.candidates.available],
                identity.source_size_wh,
            ).all()
        ):
            raise ValueError("A valid candidate is outside the source image")
        if self.heatmaps is not None and (
            self.heatmaps.source_size_wh != identity.source_size_wh
            or not np.array_equal(
                self.heatmaps.selected_window_start + self.heatmaps.selected_time_index,
                np.arange(identity.num_frames),
            )
        ):
            raise ValueError("Heatmap evidence disagrees with the source axes")


def _validate_points(
    uv_px: NDArray[np.float32],
    valid: NDArray[np.bool_],
    confidence: NDArray[np.float32],
) -> None:
    if (
        valid.ndim != 1
        or not len(valid)
        or valid.dtype != bool
        or uv_px.shape != (len(valid), 2)
        or uv_px.dtype != np.float32
        or confidence.shape != valid.shape
        or confidence.dtype != np.float32
        or not np.isfinite(uv_px).all()
        or not np.isfinite(confidence).all()
        or np.any((confidence < 0) | (confidence > 1))
    ):
        raise ValueError(
            "Expected finite float32 source pixels/scores and a boolean frame mask"
        )


@dataclass(frozen=True)
class EvidenceManifest:
    identity: ReferenceIdentity
    checkpoint_sha256: str
    camera_sha256: Mapping[str, str]

    def __post_init__(self) -> None:
        if len(self.identity.camera_ids) != 4 or set(self.camera_sha256) != set(
            self.identity.camera_ids
        ):
            raise ValueError(
                "Model evidence manifest requires exactly four camera records"
            )
        _require_sha256(self.checkpoint_sha256, *self.camera_sha256.values())
        object.__setattr__(
            self, "camera_sha256", MappingProxyType(dict(self.camera_sha256))
        )


@dataclass(frozen=True)
class ModelEvidence:
    manifest: EvidenceManifest
    manifest_sha256: str
    views: tuple[ModelBallView, ...]

    def __post_init__(self) -> None:
        _require_sha256(self.manifest_sha256)
        for camera, view in zip(
            self.manifest.identity.camera_ids, self.views, strict=True
        ):
            view.validate_for(self.manifest.identity, camera)


def save_loco_evidence(
    directory: Path,
    identity: ReferenceIdentity,
    views: tuple[ModelBallView, ...],
    *,
    checkpoint_sha256: str,
) -> str:
    """Publish per-camera checksums, then publish the clip manifest."""
    _require_sha256(checkpoint_sha256)
    if len(identity.camera_ids) != 4:
        raise ValueError("LOCO evidence requires four cameras")
    for camera, view in zip(identity.camera_ids, views, strict=True):
        view.validate_for(identity, camera)
    directory.mkdir(parents=True, exist_ok=False)
    hashes = {
        view.camera_id: save_typed(
            directory / f"view_{i}", view, ModelBallView, schema=VIEW_SCHEMA
        )
        for i, view in enumerate(views)
    }
    manifest = EvidenceManifest(identity, checkpoint_sha256, hashes)
    digest: str = save_typed(
        directory / "manifest", manifest, EvidenceManifest, schema=EVIDENCE_SCHEMA
    )
    return digest


def load_loco_evidence(directory: Path, *, expected_sha256: str) -> ModelEvidence:
    manifest = load_typed(
        directory / "manifest",
        EvidenceManifest,
        schema=EVIDENCE_SCHEMA,
        expected_sha256=expected_sha256,
    )
    views = tuple(
        load_typed(
            directory / f"view_{i}",
            ModelBallView,
            schema=VIEW_SCHEMA,
            expected_sha256=manifest.camera_sha256[camera],
        )
        for i, camera in enumerate(manifest.identity.camera_ids)
    )
    return ModelEvidence(manifest, expected_sha256, views)


@dataclass(frozen=True)
class SelectedBall2D:
    camera_id: str
    uv_px: NDArray[np.float32]
    observed: NDArray[np.bool_]
    confidence: NDArray[np.float32]
    before_loess_uv_px: NDArray[np.float32] | None = None

    def __post_init__(self) -> None:
        _validate_points(self.uv_px, self.observed, self.confidence)
        if self.before_loess_uv_px is not None:
            _validate_points(self.before_loess_uv_px, self.observed, self.confidence)
        readonly_arrays(self)


@dataclass(frozen=True)
class LocoMethodView:
    camera: PinholeCamera
    detector: ModelBallView


@dataclass(frozen=True)
class LocoMethodInput:
    """A projection geometry and model data for exactly the selected views."""

    clip_id: str
    source_size_wh: tuple[int, int]
    fps: float
    frame_indices: NDArray[np.int64]
    views: tuple[LocoMethodView, ...]


Selector = Callable[[LocoMethodInput], tuple[SelectedBall2D, ...]]


@dataclass(frozen=True)
class LocoFold:
    held_out: str | None
    input_camera_sha256: Mapping[str, str]
    selected: tuple[SelectedBall2D, ...]
    result: Ball3DResult
    elapsed_seconds: float
    cpu_seconds: float

    def __post_init__(self) -> None:
        ids = self.result.camera_ids
        if (
            tuple(view.camera_id for view in self.selected) != ids
            or set(self.input_camera_sha256) != set(ids)
            or self.held_out in ids
            or any(len(row.observed) != len(self.result.valid) for row in self.selected)
            or self.result.cameras is not None
            or self.result.time_offsets_seconds is not None
            or not np.isfinite(self.elapsed_seconds)
            or self.elapsed_seconds < 0
            or not np.isfinite(self.cpu_seconds)
            or self.cpu_seconds < 0
        ):
            raise ValueError(
                "Fold result disagrees with its retained camera/frame axes"
            )
        _require_sha256(*self.input_camera_sha256.values())
        object.__setattr__(
            self,
            "input_camera_sha256",
            MappingProxyType(dict(self.input_camera_sha256)),
        )


@dataclass(frozen=True)
class LocoRun:
    method: str
    method_config: dict[str, Any]
    code_commit: str
    identity: ReferenceIdentity
    evidence_sha256: str
    checkpoint_sha256: str
    geometry_sha256: str
    folds: tuple[LocoFold, ...]

    def __post_init__(self) -> None:
        ids = self.identity.camera_ids
        if (
            not self.method
            or not re.fullmatch(r"[0-9a-f]{40}", self.code_commit)
            or len(ids) != 4
            or tuple(fold.held_out for fold in self.folds) != (None, *ids)
        ):
            raise ValueError(
                "Expected the all-view run followed by four ordered LOCO folds"
            )
        _require_sha256(
            self.evidence_sha256, self.checkpoint_sha256, self.geometry_sha256
        )
        for fold in self.folds:
            if (
                fold.result.camera_ids != tuple(c for c in ids if c != fold.held_out)
                or len(fold.result.valid) != self.identity.num_frames
            ):
                raise ValueError("Invalid LOCO result camera/frame axes")
            if np.any(
                fold.result.used_views & ~np.stack([v.observed for v in fold.selected])
            ):
                raise ValueError("Triangulation must use real selected observations")


def raw_argmax(inputs: LocoMethodInput) -> tuple[SelectedBall2D, ...]:
    return tuple(
        SelectedBall2D(
            view.detector.camera_id,
            view.detector.raw_uv_px,
            view.detector.raw_valid,
            view.detector.raw_confidence,
        )
        for view in inputs.views
    )


def run_loco(
    geometry: FixedCourtGeometry,
    evidence: ModelEvidence,
    make_selector: Callable[[], Selector],
    *,
    method: str,
    method_config: Mapping[str, Any],
    code_commit: str,
) -> LocoRun:
    """Recreate the selector for each fold. No scoring input exists on this path."""
    identity = geometry.identity
    if evidence.manifest.identity != identity:
        raise ValueError("Fixed geometry and model evidence video identities disagree")
    ids = identity.camera_ids
    frames: NDArray[np.int64] = np.arange(identity.num_frames, dtype=np.int64)
    frames.flags.writeable = False
    available = tuple(
        LocoMethodView(camera, detector)
        for camera, detector in zip(geometry.cameras, evidence.views, strict=True)
    )
    readonly_arrays(available)
    folds = []
    scale = np.hypot(*identity.source_size_wh) / np.hypot(1920, 1080)
    for held_out in (None, *ids):
        views = tuple(view for view in available if view.camera.camera_id != held_out)
        retained = tuple(view.camera.camera_id for view in views)
        inputs = LocoMethodInput(
            identity.clip_id, identity.source_size_wh, identity.fps, frames, views
        )
        start = time.perf_counter()
        cpu_start = time.process_time()
        selected = make_selector()(inputs)
        if tuple(view.camera_id for view in selected) != retained or any(
            len(view.observed) != len(frames) for view in selected
        ):
            raise ValueError(
                "Selector changed the retained camera or source frame axis"
            )
        raw = ObjectObservations(
            retained,
            identity.source_size_wh,
            identity.fps,
            np.stack([v.uv_px for v in selected])[:, :, None, None],
            np.stack([v.confidence for v in selected])[:, :, None, None],
            np.stack([v.observed for v in selected])[:, :, None],
            np.zeros((len(selected), 1), np.int64),
        )
        grouped = single_ball_observations(raw, threshold=0.0)
        ball = reconstruct_ball(
            grouped,
            tuple(view.camera for view in views),
            fps=identity.fps,
            reprojection_px=20.0 * float(scale),
            min_frames=5,
        )
        elapsed = time.perf_counter() - start
        trajectory = ball.trajectory
        folds.append(
            LocoFold(
                held_out,
                {c: evidence.manifest.camera_sha256[c] for c in retained},
                selected,
                Ball3DResult(
                    retained,
                    frames,
                    trajectory.positions,
                    trajectory.valid,
                    trajectory.inliers,
                    diagnostics={
                        "rejection_codes": trajectory.reasons,
                        "status": ball.status,
                    },
                ),
                elapsed,
                time.process_time() - cpu_start,
            )
        )
    return LocoRun(
        method,
        dict(method_config),
        code_commit,
        identity,
        evidence.manifest_sha256,
        evidence.manifest.checkpoint_sha256,
        geometry.sha256,
        tuple(folds),
    )


def save_loco_run(directory: Path, run: LocoRun) -> str:
    digest: str = save_typed(directory, run, LocoRun, schema=RUN_SCHEMA)
    return digest


def load_loco_run(directory: Path, *, expected_sha256: str) -> LocoRun:
    run: LocoRun = load_typed(
        directory, LocoRun, schema=RUN_SCHEMA, expected_sha256=expected_sha256
    )
    return run
