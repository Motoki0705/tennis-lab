"""Value and provenance contracts for the separate player motion artifact."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from src.utils.schema.player import SMPLH_BODY_JOINT_NAMES

NODE = SCHEMA = "refined_player_motion"
VERSION = 1
LOCAL_JOINTS = SMPLH_BODY_JOINT_NAMES[1:]


class Origin(IntEnum):
    unavailable = 0
    observed_supported = 1
    corrected = 2
    recovered = 3
    interpolated = 4
    predicted = 5


class Method(IntEnum):
    unavailable = 0
    saved = 1
    one_euro = 2
    heading_window = 3
    linear = 4
    slerp = 5
    gaussian_process = 6
    yaw_with_source_tilt = 7


class GapRejection(IntEnum):
    none = 0
    no_raw_state = 1
    clip_edge = 2
    gap_limit = 3
    identity = 4
    body_segment = 5
    missing_anchor = 6
    exit_risk = 7
    scene_cut = 8
    court_discontinuity = 9
    source_discontinuity = 10
    body_shape = 11
    degenerate_heading = 12


@dataclass(frozen=True)
class Timeline:
    clip_id: str
    fps: float
    camera_ids: tuple[str, ...]
    frames: NDArray[np.int64]  # original clip frame index
    time_s: NDArray[np.float64]  # relative to the clip start
    source_frames: NDArray[np.int64]  # (T,V), original recording indices
    global_start_s: float

    def __post_init__(self) -> None:
        size = len(self.frames)
        if (
            not self.clip_id
            or not size
            or not np.isfinite(self.fps)
            or self.fps <= 0
            or not np.isfinite(self.global_start_s)
            or not self.camera_ids
            or len(set(self.camera_ids)) != len(self.camera_ids)
            or self.frames.shape != (size,)
            or self.time_s.shape != (size,)
            or self.source_frames.shape != (size, len(self.camera_ids))
            or self.frames.dtype != np.int64
            or self.source_frames.dtype != np.int64
            or min(self.frames) < 0
            or (self.source_frames < 0).any()
            or not np.isfinite(self.time_s).all()
            or (np.diff(self.frames) <= 0).any()
            or (np.diff(self.time_s) <= 0).any()
        ):
            raise ValueError("Invalid player motion timeline")


@dataclass(frozen=True)
class TrackSupport:
    global_id: NDArray[np.int32]  # (P,T), -1 where unresolved
    track_observed: NDArray[np.bool_]
    track_present: NDArray[np.bool_]
    identity_ambiguous: NDArray[np.bool_]
    fragment_join: NDArray[np.bool_]
    exit_risk: NDArray[np.bool_]
    body_segment: NDArray[np.int32]  # -1 outside a verified body segment
    body_camera: NDArray[np.int32]  # index into Timeline.camera_ids
    body_sample_frames: NDArray[np.int64]  # (P,T,2), original clip frames
    cut_before: NDArray[np.bool_]  # (T,), cut between t-1 and t
    court_break_before: NDArray[np.bool_]  # (T,)

    def continuous_pairs(self, timeline: Timeline) -> NDArray[np.bool_]:
        """A pair may share context only within one supported identity and segment."""
        safe = (
            self.track_present
            & (self.global_id >= 0)
            & (self.body_segment >= 0)
            & (self.body_camera >= 0)
            & ~self.identity_ambiguous
            & ~self.fragment_join
            & ~self.exit_risk
        )
        return (
            safe[:, :-1]
            & safe[:, 1:]
            & (self.global_id[:, :-1] == self.global_id[:, 1:])
            & (self.body_segment[:, :-1] == self.body_segment[:, 1:])
            & (self.body_camera[:, :-1] == self.body_camera[:, 1:])
            & ~self.cut_before[None, 1:]
            & ~self.court_break_before[None, 1:]
            & ~source_breaks(timeline)[None]
        )


def source_breaks(timeline: Timeline) -> NDArray[np.bool_]:
    return (np.diff(timeline.frames) != 1) | (
        np.diff(timeline.source_frames, axis=0) != 1
    ).any(1)


@dataclass(frozen=True)
class RawEvidence:
    observed: NDArray[np.bool_]  # (P,T)
    root_valid: NDArray[np.bool_]
    heading_valid: NDArray[np.bool_]  # saved left-axis yaw validity
    mesh_valid: NDArray[np.bool_]
    root_rejection: NDArray[np.uint8]
    mesh_reprojection_px: NDArray[np.float32]
    mesh_gate_px: float
    observed_coco17: NDArray[np.float32]  # (P,T,17,3)
    observed_coco17_valid: NDArray[np.bool_]
    observed_coco17_rejection: NDArray[np.uint8]
    inlier_views: NDArray[np.bool_]  # (P,T,V,17)
    confidence: NDArray[np.float32]  # (P,T,V,17), detector confidence
    reprojection_px: NDArray[np.float32]  # (P,T,V,17), fixed triangulation input


@dataclass(frozen=True)
class OneEuroConfig:
    min_cutoff_hz: float = 1.0
    beta_hz_per_rad_s: float = 0.7
    derivative_cutoff_hz: float = 1.0

    def __post_init__(self) -> None:
        if (
            not np.isfinite(
                [self.min_cutoff_hz, self.beta_hz_per_rad_s, self.derivative_cutoff_hz]
            ).all()
            or min(self.min_cutoff_hz, self.derivative_cutoff_hz) <= 0
            or self.beta_hz_per_rad_s < 0
        ):
            raise ValueError("Invalid One Euro cutoffs or beta")
        for name in ("min_cutoff_hz", "beta_hz_per_rad_s", "derivative_cutoff_hz"):
            object.__setattr__(self, name, float(getattr(self, name)))


A2_WINDOWS_S = (0.15, 0.30)
A2_STRENGTHS_S4 = (1e-6, 4e-6, 16e-6)


@dataclass(frozen=True)
class HeadingWindowConfig:
    window_s: float = 0.15
    strength_s4: float = 4e-6
    huber_rad: float = float(np.deg2rad(20))
    iterations: int = 6

    def __post_init__(self) -> None:
        if (
            self.window_s not in A2_WINDOWS_S
            or self.strength_s4 not in A2_STRENGTHS_S4
            or not np.isfinite(self.huber_rad)
            or not 0 < self.huber_rad < np.pi
            or self.iterations < 1
        ):
            raise ValueError("Invalid robust heading window settings")
        for name in ("window_s", "strength_s4", "huber_rad"):
            object.__setattr__(self, name, float(getattr(self, name)))


@dataclass(frozen=True)
class GPConfig:
    context_frames_per_side: int = 6
    length_s: float = 0.08
    context_noise_ratio: float = 0.01
    kernel: Literal["squared_exponential"] = "squared_exponential"
    endpoints: Literal["exact_linear_bridge"] = "exact_linear_bridge"

    def __post_init__(self) -> None:
        if (
            self.context_frames_per_side < 1
            or not np.isfinite([self.length_s, self.context_noise_ratio]).all()
            or min(self.length_s, self.context_noise_ratio) <= 0
            or self.kernel != "squared_exponential"
            or self.endpoints != "exact_linear_bridge"
        ):
            raise ValueError("Invalid endpoint-conditioned root GP settings")
        for name in ("length_s", "context_noise_ratio"):
            object.__setattr__(self, name, float(getattr(self, name)))


@dataclass(frozen=True)
class RefinementConfig:
    heading: Literal["saved", "one_euro", "window"] = "saved"
    gap: Literal["none", "linear", "gaussian_process"] = "none"
    gap_limit_s: float = 0.20
    min_forward_projection: float = 0.10
    one_euro: OneEuroConfig = field(default_factory=OneEuroConfig)
    window: HeadingWindowConfig = field(default_factory=HeadingWindowConfig)
    gp: GPConfig = field(default_factory=GPConfig)

    def __post_init__(self) -> None:
        if (
            self.heading not in ("saved", "one_euro", "window")
            or self.gap not in ("none", "linear", "gaussian_process")
            or not np.isfinite(self.gap_limit_s)
            or not 0 < self.gap_limit_s <= 0.20
            or not np.isfinite(self.min_forward_projection)
            or not 0 < self.min_forward_projection <= 1
        ):
            raise ValueError("Invalid player motion refinement settings")
        for name in ("gap_limit_s", "min_forward_projection"):
            object.__setattr__(self, name, float(getattr(self, name)))


@dataclass(frozen=True)
class FieldEvidence:
    valid: NDArray[np.bool_]
    origin: NDArray[np.uint8]
    method: NDArray[np.uint8]
    rejection: NDArray[np.uint8]
    support_views: NDArray[np.bool_]  # (P,T,V), union over supporting anchors/context
    anchor_frames: NDArray[np.int64]  # (P,T,2), -1 where the value is unavailable
    latest_source_frame: NDArray[np.int64]  # includes known body sampling
    latest_refinement_frame: NDArray[
        np.int64
    ]  # isolating future access by this component
    missing_frames: NDArray[np.int32]  # count of frames in this field's missing run
    correction: NDArray[np.float32]  # signed rad for heading, NaN without comparison

    def validate(self, shape: tuple[int, int], views: int) -> None:
        declarations = (
            (self.valid, shape, np.bool_),
            (self.origin, shape, np.uint8),
            (self.method, shape, np.uint8),
            (self.rejection, shape, np.uint8),
            (self.support_views, (*shape, views), np.bool_),
            (self.anchor_frames, (*shape, 2), np.int64),
            (self.latest_source_frame, shape, np.int64),
            (self.latest_refinement_frame, shape, np.int64),
            (self.missing_frames, shape, np.int32),
            (self.correction, shape, np.float32),
        )
        if any(
            value.shape != expected or value.dtype != dtype
            for value, expected, dtype in declarations
        ):
            raise ValueError("Invalid player field evidence dimensions or dtype")
        if (
            not np.isin(self.origin, list(Origin)).all()
            or not np.isin(self.method, list(Method)).all()
            or not np.isin(self.rejection, list(GapRejection)).all()
            or (self.origin == Origin.predicted).any()
            or not np.array_equal(self.valid, self.origin != Origin.unavailable)
            or not np.array_equal(self.valid, self.method != Method.unavailable)
            or not np.array_equal(self.valid, self.rejection == GapRejection.none)
            or not np.array_equal(self.valid, self.anchor_frames[..., 0] >= 0)
            or (self.anchor_frames[~self.valid] != -1).any()
            or (self.anchor_frames[..., 1] < self.anchor_frames[..., 0]).any()
            or (self.latest_source_frame < self.anchor_frames[..., 1]).any()
            or not np.array_equal(self.valid, self.latest_refinement_frame >= 0)
            or (self.latest_source_frame < self.latest_refinement_frame).any()
            or (self.missing_frames < 0).any()
            or ((self.origin == Origin.interpolated) & (self.missing_frames == 0)).any()
            or np.isinf(self.correction).any()
            or self.support_views[~self.valid].any()
        ):
            raise ValueError("Inconsistent player field validity or provenance")


@dataclass(frozen=True)
class MotionState:
    root_m: NDArray[np.float32]
    rotation: NDArray[np.float64]  # (P,T,3,3), active body-to-court
    local_pose: NDArray[np.float32]  # (P,T,63), local axis-angle rad
    root: FieldEvidence
    heading: FieldEvidence
    pose: FieldEvidence

    @property
    def mesh_valid(self) -> NDArray[np.bool_]:
        return self.root.valid & self.heading.valid & self.pose.valid


@dataclass(frozen=True)
class BodyModelIdentity:
    architecture: str
    asset_sha256: dict[str, str]
    faces_sha256: str
    vertex_count: int
    face_count: int
    local_joints: tuple[str, ...]


@dataclass(frozen=True)
class MotionProvenance:
    benchmark_manifest_sha256: str
    evaluation_manifest_sha256: str
    raw_index_sha256: str
    raw_export_sha256: str
    raw_metadata_sha256: str
    raw_scene_node: str
    # Contains the raw SceneResult producer and all upstream pins used here.
    input_refs: dict[str, dict[str, Any]]
    code_commit: str
    code_sha256: str
    court_reference: dict[str, Any]
    body_model: BodyModelIdentity
    uncertainty_model: Literal["unavailable"] = "unavailable"


@dataclass(frozen=True)
class RefinedPlayerMotion:
    timeline: Timeline
    player_ids: NDArray[np.int64]
    tracks: TrackSupport
    raw: RawEvidence
    state: MotionState
    betas: NDArray[np.float32]
    scale: NDArray[np.float64]
    forward_heading_rad: NDArray[np.float64]
    render_yaw_rad: NDArray[np.float32]
    render_compensation: NDArray[np.float32]
    # Root-centered, scaled posed mesh. World vertices use state.rotation and root_m.
    vertices_local: NDArray[np.float32]
    joints_court: NDArray[np.float32]  # regressed COCO17, separate from raw observation
    config: RefinementConfig
    provenance: MotionProvenance

    def __post_init__(self) -> None:
        players, frames = len(self.player_ids), len(self.timeline.frames)
        shape = (players, frames)
        views = len(self.timeline.camera_ids)
        for evidence in (self.state.root, self.state.heading, self.state.pose):
            evidence.validate(shape, views)
        model = self.provenance.body_model
        if (
            self.player_ids.shape != (players,)
            or self.player_ids.dtype != np.int64
            or len(np.unique(self.player_ids)) != players
            or self.state.root_m.shape != (*shape, 3)
            or self.state.rotation.shape != (*shape, 3, 3)
            or self.state.local_pose.shape != (*shape, len(LOCAL_JOINTS) * 3)
            or self.state.root_m.dtype != np.float32
            or self.state.rotation.dtype != np.float64
            or self.state.local_pose.dtype != np.float32
            or self.betas.shape != (players, 10)
            or self.scale.shape != (players,)
            or self.forward_heading_rad.shape != shape
            or self.render_yaw_rad.shape != shape
            or self.render_compensation.shape != (*shape, 3)
            or self.vertices_local.shape != (*shape, model.vertex_count, 3)
            or self.vertices_local.dtype != np.float32
            or self.joints_court.shape != (*shape, 17, 3)
            or model.local_joints != LOCAL_JOINTS
            or not re.fullmatch(r"[0-9a-f]{40}", self.provenance.code_commit)
            or not re.fullmatch(r"[0-9a-f]{64}", self.provenance.code_sha256)
        ):
            raise ValueError("Invalid refined player motion artifact")
        if (
            not np.array_equal(
                self.state.heading.valid, np.isfinite(self.forward_heading_rad)
            )
            or not np.isfinite(self.joints_court[self.state.mesh_valid]).all()
            or not (self.scale[self.state.mesh_valid.any(1)] > 0).all()
        ):
            raise ValueError(
                "Refined player state lacks valid heading, geometry or scale"
            )

    def mesh_court(self, player: int, frames: NDArray[np.int64]) -> NDArray[np.float32]:
        """Materialize the same body-to-court transform used by the saved joints."""
        if not self.state.mesh_valid[player, frames].all():
            raise ValueError("Cannot materialize an unavailable player mesh")
        return np.asarray(
            self.vertices_local[player, frames]
            @ self.state.rotation[player, frames].swapaxes(-2, -1)
            + self.state.root_m[player, frames, None],
            dtype=np.float32,
        )
