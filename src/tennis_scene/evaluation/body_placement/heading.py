"""Observation-only heading references on the native player/frame axes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.utils.geometry.triangulation import PinholeCamera

_SHOULDER = (5, 6)
_HIP = (11, 12)
_EYES = (1, 2)
_EARS = (3, 4)
_TORSO = (*_SHOULDER, *_HIP)
_SWAP_PAIRS = (_SHOULDER, _HIP, _EYES, _EARS)

_MIN_WIDTH_M = 0.12
_TORSO_AGREEMENT = np.cos(np.deg2rad(35.0))
_FACE_AXIS_FRACTION = 0.65
_MIN_VIEWS = 2
_STRONG_CONFIDENCE = 0.50
_STRONG_RMS_PX = 8.0
_MIN_HORIZONTAL_FORWARD = 0.10


class FaceRule(Enum):
    NOSE_EARS = "nose_ears"
    NOSE_EARS_OR_EYES = "nose_ears_or_eyes"


class HeadingReason(IntEnum):
    VALID = 0
    TORSO_MISSING = 1
    TORSO_TOO_NARROW = 2
    TORSO_DISAGREEMENT = 3
    FACE_MISSING = 4
    FACE_INSUFFICIENT_SHARED_VIEWS = 5
    FACE_INDETERMINATE = 6
    FACE_CONFLICT = 7


def _front_from_pair(
    joints: NDArray[np.floating],
    valid: NDArray[np.bool_],
    pair: tuple[int, int],
    minimum_width: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    left, right = pair
    # Anatomical rightward axis crossed on the left by court +Z points forward.
    axis = np.asarray(joints[..., right, :2] - joints[..., left, :2], dtype=np.float64)
    normal = axis[..., [1, 0]] * (-1.0, 1.0)
    width = np.where(
        valid[..., left] & valid[..., right], np.linalg.norm(axis, axis=-1), np.nan
    )
    return (
        np.divide(
            normal,
            width[..., None],
            out=np.full_like(normal, np.nan),
            where=width[..., None] >= minimum_width,
        ),
        width,
    )


@dataclass(frozen=True)
class TorsoDirection:
    pelvis_xy: NDArray[np.float64]
    chest_xy: NDArray[np.float64]
    labels_consistent: NDArray[np.bool_]


def torso_direction(
    joints: NDArray[np.floating], valid: NDArray[np.bool_]
) -> TorsoDirection:
    """Label-signed torso normals used by the v1 trace."""
    pelvis, _ = _front_from_pair(joints, valid, _HIP, 0.08)
    chest, _ = _front_from_pair(joints, valid, _SHOULDER, 0.08)
    return TorsoDirection(pelvis, chest, np.sum(pelvis * chest, axis=-1) >= 0.5)


def _face_projection(
    normal: NDArray[np.float64],
    cue_xy: NDArray[np.floating],
    minimum_offset_m: float | NDArray[np.float64],
    minimum_fraction: float,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    projection = np.sum(cue_xy * normal, axis=-1)
    magnitude = np.abs(projection)
    return projection, (magnitude >= minimum_offset_m) & (
        magnitude >= minimum_fraction * np.linalg.norm(cue_xy, axis=-1)
    )


def face_signed_heading(
    joints: NDArray[np.floating],
    valid: NDArray[np.bool_],
    torso: TorsoDirection,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Reproduce the v1 torso heading from the nose and ear midpoint."""
    axis = torso.pelvis_xy + torso.chest_xy
    axis = np.divide(
        axis,
        np.linalg.norm(axis, axis=-1, keepdims=True),
        out=np.full_like(axis, np.nan),
        where=torso.labels_consistent[..., None],
    )
    cue = joints[..., 0, :2] - joints[..., 3:5, :2].mean(axis=-2)
    projection, qualified = _face_projection(axis, cue, 0.03, 0.50)
    available = (
        torso.labels_consistent & valid[..., [0, *_EARS]].all(axis=-1) & qualified
    )
    return np.where(
        available[..., None], axis * np.sign(projection[..., None]), np.nan
    ), available


def _azimuth(xy: NDArray[np.float64]) -> NDArray[np.float64]:
    angle = np.arctan2(xy[..., 1], xy[..., 0])
    return np.where(angle == np.pi, -np.pi, angle)


def heading_difference_rad(
    target: NDArray[np.floating], reference: NDArray[np.floating]
) -> NDArray[np.float64]:
    """Signed principal difference from reference to target in [-pi, pi)."""
    delta = np.asarray(target, dtype=np.float64) - reference
    return _azimuth(np.stack((np.cos(delta), np.sin(delta)), axis=-1))


def physical_heading_rad(
    body_to_court: NDArray[np.floating], valid: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """Court azimuth of neutral SMPL +Z, the renderer's front axis."""
    if body_to_court.shape != (*valid.shape, 3, 3) or valid.dtype != np.bool_:
        raise ValueError("Body-to-court rotation and validity axes disagree")
    if not np.isfinite(body_to_court[valid]).all():
        raise ValueError("Valid body-to-court rotations must be finite")
    front = np.asarray(body_to_court[..., :2, 2], dtype=np.float64)
    supported = valid & (np.linalg.norm(front, axis=-1) >= _MIN_HORIZONTAL_FORWARD)
    return np.where(supported, _azimuth(front), np.nan)


@dataclass(frozen=True)
class _FaceEvidence:
    indices: NDArray[np.int64]
    cue_xy: NDArray[np.floating]
    measured: NDArray[np.bool_]
    shared_views: NDArray[np.int64]
    confidence: NDArray[np.float64]
    strong: NDArray[np.bool_]
    minimum_offset_m: NDArray[np.float64]


def _face_evidence(
    joints: NDArray[np.floating],
    measured: NDArray[np.bool_],
    inliers: NDArray[np.bool_],
    mean_confidence: NDArray[np.float64],
    strong_joint: NDArray[np.bool_],
    rule: FaceRule,
) -> _FaceEvidence:
    cues = [(0, *_EARS)]
    minimum_offsets = [0.035]
    if rule is FaceRule.NOSE_EARS_OR_EYES:
        cues.append((0, *_EYES))
        minimum_offsets.append(0.020)
    indices = np.asarray(cues, dtype=np.int64)
    landmarks = joints[..., indices, :2]
    return _FaceEvidence(
        indices,
        landmarks[..., 0, :] - landmarks[..., 1:, :].mean(axis=-2),
        measured[..., indices].all(axis=-1),
        inliers[..., indices].all(axis=-1).sum(axis=-2),
        mean_confidence[..., indices],
        strong_joint[..., indices].all(axis=-1),
        np.asarray(minimum_offsets),
    )


def _torso_reason(width: NDArray[np.float64]) -> NDArray[np.uint8]:
    return np.select(
        (width >= _MIN_WIDTH_M, np.isfinite(width)),
        (HeadingReason.VALID, HeadingReason.TORSO_TOO_NARROW),
        default=HeadingReason.TORSO_MISSING,
    ).astype(np.uint8)


def _signed_columns(
    prefix: str,
    normal: NDArray[np.float64],
    torso_reason: NDArray[np.uint8],
    torso_views: NDArray[np.int64],
    face: _FaceEvidence,
) -> tuple[dict[str, NDArray[Any]], NDArray[np.bool_]]:
    offset, qualified = _face_projection(
        normal[..., None, :], face.cue_xy, face.minimum_offset_m, _FACE_AXIS_FRACTION
    )
    shared = face.measured & (face.shared_views >= _MIN_VIEWS)
    signs = shared & qualified
    conflict = (signs & (offset > 0)).any(axis=-1) & (signs & (offset < 0)).any(axis=-1)
    face_reason = np.select(
        (conflict, signs.any(axis=-1), shared.any(axis=-1), face.measured.any(axis=-1)),
        (
            HeadingReason.FACE_CONFLICT,
            HeadingReason.VALID,
            HeadingReason.FACE_INDETERMINATE,
            HeadingReason.FACE_INSUFFICIENT_SHARED_VIEWS,
        ),
        default=HeadingReason.FACE_MISSING,
    ).astype(np.uint8)
    reason = np.where(torso_reason == HeadingReason.VALID, face_reason, torso_reason)
    valid = reason == HeadingReason.VALID
    selected = np.argmax(signs, axis=-1)
    sign = np.sign(np.take_along_axis(offset, selected[..., None], axis=-1))
    face_views = np.take_along_axis(face.shared_views, selected[..., None], axis=-1)[
        ..., 0
    ]
    confidence = np.take_along_axis(
        face.confidence, selected[..., None, None], axis=-2
    )[..., 0, :]
    return {
        f"{prefix}_heading_rad": np.where(valid, _azimuth(normal * sign), np.nan),
        f"{prefix}_heading_reason": reason,
        f"{prefix}_heading_face_keypoints": np.where(
            valid[..., None], face.indices[selected], -1
        ),
        f"{prefix}_heading_face_confidence": np.where(
            valid[..., None], confidence, np.nan
        ),
        f"{prefix}_heading_support_views": np.where(
            valid, np.minimum(torso_views, face_views), 0
        ),
    }, valid & (signs & face.strong).any(axis=-1)


def _swap_evidence(
    xyz: NDArray[np.floating],
    cameras: Sequence[PinholeCamera],
    pixels: NDArray[np.floating],
    visible: NDArray[np.bool_],
    confidence: NDArray[np.floating],
    inliers: NDArray[np.bool_],
    joint_views: NDArray[np.int64],
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    left, right = np.asarray(_SWAP_PAIRS).T
    projections = [camera.project(xyz) for camera in cameras]
    uv = np.stack([p for p, _ in projections], axis=-3)
    front = np.stack([ok for _, ok in projections], axis=-2)
    usable = visible & front & (confidence >= _STRONG_CONFIDENCE) & ~inliers
    usable &= joint_views[..., None, :] >= _MIN_VIEWS
    a, b = uv[..., left, :], uv[..., right, :]
    x, y = pixels[..., left, :], pixels[..., right, :]
    tested = (
        usable[..., left] & usable[..., right] & (np.linalg.norm(a - b, axis=-1) >= 4.0)
    )
    original = (np.linalg.norm(a - x, axis=-1) + np.linalg.norm(b - y, axis=-1)) / 2
    exchanged = (np.linalg.norm(a - y, axis=-1) + np.linalg.norm(b - x, axis=-1)) / 2
    suspected = tested & (original - exchanged >= 6.0) & (exchanged < 0.65 * original)
    return tested, suspected


def heading_reference_columns(
    trace: Mapping[str, NDArray[Any]],
    cameras: Sequence[PinholeCamera],
    *,
    face_rule: FaceRule = FaceRule.NOSE_EARS,
) -> dict[str, NDArray[Any]]:
    """Compute face-signed headings and the fixed scoring cohort from v1 inputs."""
    if not isinstance(face_rule, FaceRule):
        raise ValueError(f"Unknown face evidence rule: {face_rule!r}")
    xyz, measured = trace["measured_joints_court_m"], trace["measured_joints_valid"]
    inliers, residual = (
        trace["triangulation_inliers"],
        trace["triangulation_reprojection_px"],
    )
    pixels, visible = trace["observations_px"], trace["observation_visibility"]
    confidence = trace["observation_confidence"]
    frame_ambiguous, id_ambiguous = trace["frame_ambiguous"], trace["id_ambiguous"]
    shape = measured.shape[:-1]
    per_view = (*shape, len(cameras), 17)
    if (
        len(shape) != 2
        or measured.shape[-1] != 17
        or xyz.shape != (*measured.shape, 3)
        or len(cameras) < _MIN_VIEWS
        or tuple(camera.camera_id for camera in cameras) != tuple(trace["camera_ids"])
        or pixels.shape != (*per_view, 2)
        or any(
            array.shape != per_view
            for array in (inliers, residual, visible, confidence)
        )
        or any(mask.shape != shape for mask in (frame_ambiguous, id_ambiguous))
        or any(
            mask.dtype != np.bool_
            for mask in (measured, inliers, visible, frame_ambiguous, id_ambiguous)
        )
    ):
        raise ValueError(
            "Heading reference inputs must share the player/frame and camera axes"
        )
    if (
        not np.isfinite(xyz[measured]).all()
        or not np.isfinite(pixels[visible]).all()
        or not np.isfinite(confidence[inliers | visible]).all()
        or not np.isfinite(residual[inliers]).all()
    ):
        raise ValueError("Measured heading reference inputs must be finite")

    # Ignore rejected joints even if the triangulation retained provisional inliers.
    inliers = inliers & measured[..., None, :]
    joint_views = inliers.sum(axis=-2)
    divisor = np.maximum(joint_views, 1)
    mean_confidence = np.where(inliers, confidence, 0).sum(axis=-2) / divisor
    rms = np.sqrt(np.where(inliers, residual**2, 0).sum(axis=-2) / divisor)
    strong_joint = (
        (joint_views >= _MIN_VIEWS)
        & (mean_confidence >= _STRONG_CONFIDENCE)
        & (rms <= _STRONG_RMS_PX)
    )
    face = _face_evidence(
        xyz, measured, inliers, mean_confidence, strong_joint, face_rule
    )

    hip, hip_m = _front_from_pair(xyz, measured, _HIP, _MIN_WIDTH_M)
    shoulder, shoulder_m = _front_from_pair(xyz, measured, _SHOULDER, _MIN_WIDTH_M)
    hip_reason, shoulder_reason = _torso_reason(hip_m), _torso_reason(shoulder_m)
    hip_ok, shoulder_ok = (
        hip_reason == HeadingReason.VALID,
        shoulder_reason == HeadingReason.VALID,
    )
    agreement = (hip * shoulder).sum(axis=-1)
    both = hip_ok & shoulder_ok
    conflict = both & (agreement < 0)
    disagree = both & (np.abs(agreement) < _TORSO_AGREEMENT)
    axis_ok = (hip_ok | shoulder_ok) & ~disagree
    combined_reason = _torso_reason(np.fmax(hip_m, shoulder_m))
    combined_reason[disagree] = HeadingReason.TORSO_DISAGREEMENT
    aligned_hip = hip * np.where(conflict, -1, 1)[..., None]
    combined = np.where(hip_ok[..., None], aligned_hip, 0) + np.where(
        shoulder_ok[..., None], shoulder, 0
    )
    combined = np.divide(
        combined,
        np.linalg.norm(combined, axis=-1, keepdims=True),
        out=np.full_like(combined, np.nan),
        where=axis_ok[..., None],
    )

    hip_views = joint_views[..., list(_HIP)].min(axis=-1)
    shoulder_views = joint_views[..., list(_SHOULDER)].min(axis=-1)
    combined_views = np.where(
        both,
        np.minimum(hip_views, shoulder_views),
        np.where(hip_ok, hip_views, shoulder_views),
    )
    columns, strong_face = _signed_columns(
        "reference", combined, combined_reason, combined_views, face
    )
    strong = (
        strong_face
        & both
        & ~conflict
        & strong_joint[..., list(_TORSO)].all(axis=-1)
        & ~frame_ambiguous
        & ~id_ambiguous
    )
    tested, suspect = _swap_evidence(
        xyz, cameras, pixels, visible, confidence, inliers, joint_views
    )
    any_swap = suspect.any(axis=(-1, -2))
    return {
        **columns,
        **_signed_columns("reference_hip", hip, hip_reason, hip_views, face)[0],
        **_signed_columns(
            "reference_shoulder", shoulder, shoulder_reason, shoulder_views, face
        )[0],
        "reference_joint_support_views": joint_views,
        "reference_hip_width_m": hip_m,
        "reference_shoulder_width_m": shoulder_m,
        "reference_torso_axis_valid": axis_ok,
        "reference_torso_label_conflict": conflict,
        "reference_heading_strong": strong,
        "reference_lr_swap_tested": tested,
        "reference_lr_swap_suspect": suspect,
        "reference_lr_swap_suspected": any_swap,
        "heading_score_mask": strong & ~any_swap,
    }


def player_frame_keys(trace: Mapping[str, NDArray[Any]]) -> NDArray[np.void]:
    """Return the native row keys shared by reference headings and R_final."""
    ids, frames, times = trace["player_ids"], trace["frame"], trace["time_s"]
    segments = trace["body_segment_id"]
    if (
        any(axis.ndim != 1 for axis in (ids, frames, times))
        or frames.shape != times.shape
        or segments.shape != (ids.size, frames.size)
        or any(axis.dtype.kind not in "iu" for axis in (ids, frames, segments))
        or len(np.unique(ids)) != ids.size
        or np.any(frames[1:] <= frames[:-1])
        or not np.isfinite(times).all()
        or np.any(times[1:] <= times[:-1])
    ):
        raise ValueError(
            "Expected unique player IDs and a shared, increasing native timeline"
        )
    keys = np.empty(
        segments.shape,
        dtype=[
            ("frame", np.int64),
            ("time_s", np.float64),
            ("raw_player_id", np.int64),
            ("body_segment_id", np.int64),
        ],
    )
    keys["frame"], keys["time_s"] = frames, times
    keys["raw_player_id"], keys["body_segment_id"] = ids[:, None], segments
    return keys
