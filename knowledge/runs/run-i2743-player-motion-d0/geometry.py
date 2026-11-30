"""Measure physical forward and COCO17 support from saved v5 observations."""

import numpy as np
from scipy.spatial.transform import Rotation

from src.utils.geometry.matrices import SMPL_Y_UP_TO_COURT_Z_UP

TORSO = (5, 6, 11, 12)
LR_PAIRS = ((5, 6), (11, 12), (1, 2), (3, 4))
MIN_WIDTH_M = 0.12
AXIS_AGREEMENT = np.cos(np.deg2rad(35))
FACE_SIGN_LIMITS_M = (0.035, 0.020)  # nose versus ears or eyes, respectively
FACE_AXIS_FRACTION = 0.65
STRONG_CONFIDENCE = 0.50
STRONG_RMS_PX = 8.0
MIN_PROJECTED_FORWARD = 0.10


def angle_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    delta = a - b
    return np.arctan2(np.sin(delta), np.cos(delta))


def rotation_z(yaw: np.ndarray) -> np.ndarray:
    return Rotation.from_rotvec(
        np.column_stack((np.zeros((len(yaw), 2)), yaw))
    ).as_matrix()


def render_rotation(yaw: np.ndarray, compensation: np.ndarray) -> np.ndarray:
    encoded = Rotation.from_rotvec(compensation).as_matrix()
    return rotation_z(yaw) @ SMPL_Y_UP_TO_COURT_Z_UP @ encoded.swapaxes(-2, -1)


def final_heading(scene: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    yaw, valid = scene["player_yaw"], scene["player_smpl_valid"]
    rotation = np.full((*yaw.shape, 3, 3), np.nan)
    rotation[valid] = render_rotation(yaw[valid], scene["smpl_global_orient"][valid])
    recovered_yaw = np.arctan2(rotation[..., 1, 0], rotation[..., 0, 0])
    if np.max(np.abs(angle_difference(recovered_yaw[valid], yaw[valid]))) > 2e-5:
        raise ValueError(
            "Decoded rendering rotation does not preserve archived left-axis yaw"
        )
    forward = rotation[..., :2, 2]  # neutral SMPL(+Z), as used by player_view
    horizontal_norm = np.linalg.norm(forward, axis=-1)
    supported = valid & (horizontal_norm >= MIN_PROJECTED_FORWARD)
    physical = np.where(supported, np.arctan2(forward[..., 1], forward[..., 0]), np.nan)
    return {
        "rotation_final": rotation,
        "forward_rad": physical,
        "forward_horizontal_norm": horizontal_norm,
        "left_axis_yaw_rad": np.where(scene["player_heading_valid"], yaw, np.nan),
    }


def mean_supported(values: np.ndarray, mask: np.ndarray, axis: int) -> np.ndarray:
    count = mask.sum(axis)
    return np.divide(np.where(mask, values, 0).sum(axis), np.maximum(count, 1))


def reference_heading(
    xyz: np.ndarray,
    measured: np.ndarray,
    inliers: np.ndarray,
    confidence: np.ndarray,
    residual: np.ndarray,
    ambiguous: np.ndarray,
) -> dict[str, np.ndarray]:
    """Resolve an undirected torso axis using symmetric facial landmarks."""
    support = inliers.sum(axis=-2)
    conf = mean_supported(confidence, inliers, -2)
    rms = np.sqrt(mean_supported(residual**2, inliers, -2))
    strong_point = (
        measured & (support >= 2) & (conf >= STRONG_CONFIDENCE) & (rms <= STRONG_RMS_PX)
    )
    lhs = np.array([5, 11])
    rhs = np.array([6, 12])
    axis = xyz[..., lhs, :2] - xyz[..., rhs, :2]
    width = np.linalg.norm(axis, axis=-1)
    pair = measured[..., lhs] & measured[..., rhs] & (width >= MIN_WIDTH_M)
    unit = axis / np.maximum(width[..., None], MIN_WIDTH_M)
    agreement = np.sum(unit[..., 0, :] * unit[..., 1, :], axis=-1)
    conflict = pair.all(-1) & (agreement < 0)
    disagree = pair.all(-1) & (np.abs(agreement) < AXIS_AGREEMENT)
    aligned_hip = unit[..., 1, :] * np.where(conflict, -1, 1)[..., None]
    left = np.where(pair[..., 0, None], unit[..., 0, :], 0) + np.where(
        pair[..., 1, None], aligned_hip, 0
    )
    left /= np.maximum(np.linalg.norm(left, axis=-1, keepdims=True), 1e-12)
    axis_ok = pair.any(-1) & ~disagree
    # In court coordinates, physical neutral forward is left cross up.
    normal = np.stack((left[..., 1], -left[..., 0]), axis=-1)
    signs, quality, common_views, offsets = [], [], [], []
    for (a, b), minimum in zip(((3, 4), (1, 2)), FACE_SIGN_LIMITS_M, strict=True):
        triple = [0, a, b]
        diff = xyz[..., 0, :2] - xyz[..., [a, b], :2].mean(axis=-2)
        offset = (normal * diff).sum(-1)
        projected = np.linalg.norm(diff, axis=-1)
        shared = inliers[..., triple].all(-1).sum(-1)
        have_sign = (
            axis_ok
            & measured[..., triple].all(-1)
            & (shared >= 2)
            & (np.abs(offset) >= minimum)
            & (np.abs(offset) >= FACE_AXIS_FRACTION * projected)
        )
        sign = np.where(have_sign, np.sign(offset), 0)
        signs.append(sign)
        quality.append(have_sign & strong_point[..., triple].all(-1))
        common_views.append(shared)
        offsets.append(offset)
    ears, eyes = signs
    signs_conflict = (ears * eyes) < 0
    face = np.where(ears != 0, ears, eyes)
    face_valid = (face != 0) & ~signs_conflict
    strong = (
        face_valid
        & (quality[0] | quality[1])
        & pair.all(-1)
        & ~conflict
        & strong_point[..., list(TORSO)].all(-1)
        & ~ambiguous
    )
    base_angle = np.arctan2(normal[..., 1], normal[..., 0])
    return {
        "axis_valid": axis_ok,
        "any_torso_pair": pair.any(-1),
        "torso_label_conflict": conflict,
        "torso_axis_disagreement": disagree,
        "label_only_rad": np.where(axis_ok, base_angle, np.nan),
        "face_ear": ears != 0,
        "face_eye": eyes != 0,
        "face_conflict": signs_conflict,
        "face_sign_against_labels": face_valid & (face < 0),
        "reference_rad": np.where(
            face_valid, angle_difference(base_angle + (face < 0) * np.pi, 0), np.nan
        ),
        "reference_strong": strong,
        "joint_support_views": support,
        "joint_confidence_mean": np.where(measured, conf, np.nan),
        "joint_reprojection_rms_px": np.where(measured, rms, np.nan),
        "face_common_views": np.stack(common_views, axis=-1),
        "face_axis_offset_m": np.stack(offsets, axis=-1),
    }


def swap_evidence(
    projected: np.ndarray,
    front: np.ndarray,
    uv: np.ndarray,
    confidence: np.ndarray,
    measured: np.ndarray,
    inliers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Count pair swaps compatible with a camera's saved observations."""
    left, right = np.array(LR_PAIRS).T
    standard = np.linalg.norm(projected[..., left, :] - uv[..., left, :], axis=-1)
    standard += np.linalg.norm(projected[..., right, :] - uv[..., right, :], axis=-1)
    swapped = np.linalg.norm(projected[..., left, :] - uv[..., right, :], axis=-1)
    swapped += np.linalg.norm(projected[..., right, :] - uv[..., left, :], axis=-1)
    separation = np.linalg.norm(
        projected[..., left, :] - projected[..., right, :], axis=-1
    )
    evaluated = (
        (confidence[..., left] >= STRONG_CONFIDENCE)
        & (confidence[..., right] >= STRONG_CONFIDENCE)
        & front[..., left]
        & front[..., right]
        & measured[..., left]
        & measured[..., right]
        & (separation >= 4.0)
    )
    suspect = evaluated & (standard - swapped >= 12.0) & (swapped < 0.65 * standard)
    neither_inlier = ~inliers[..., left] & ~inliers[..., right]
    return evaluated, suspect, neither_inlier
