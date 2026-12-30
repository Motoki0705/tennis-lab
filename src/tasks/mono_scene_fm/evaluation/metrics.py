"""One fixed within-team correspondence per generated clip-view."""

from __future__ import annotations

import numpy as np

from src.utils.geometry.triangulation import PinholeCamera
from src.utils.schema.player import SMPLH_JOINT_IDX

from ..features.inputs import Row
from ..training.data import Example
from .body import Motion

PRIMARY = ("ball_m", "pelvis_m", "mpjpe_mm")
ACCELERATION = ("pelvis_accel_mm", "smpl22_accel_mm")
RATIOS = ("pelvis_accel_ratio", "smpl22_accel_ratio")
DEVELOPMENT = (
    *PRIMARY,
    "pelvis_px",
    "ball_motion_m",
    "pelvis_motion_m",
    *ACCELERATION,
    *RATIOS,
)
ARMS = [
    SMPLH_JOINT_IDX[name]
    for name in ("left_elbow", "right_elbow", "left_wrist", "right_wrist")
]
Metrics = dict[str, float | None]


def distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    result: np.ndarray = np.linalg.norm(a - b, axis=-1)
    return result


def correspondence(
    pred: np.ndarray,
    truth: np.ndarray,
    valid: np.ndarray,
    present: np.ndarray | None = None,
) -> tuple[list[int], np.ndarray]:
    """Return the prediction slot for each teacher and diagnostic ID changes.

    A side with an empty slot keeps its order: the empty prediction is no player.
    """
    order = list(range(4))
    switches: np.ndarray = np.zeros(4, dtype=np.int64)
    for first in (0, 2):
        pair = slice(first, first + 2)
        if present is not None and not present[pair].all():
            continue
        p, t, mask = pred[:, pair], truth[:, pair], valid[:, pair]
        direct = distance(p, t)
        swapped = distance(p[:, ::-1], t)
        if swapped[mask].sum() < direct[mask].sum():
            order[pair] = [first + 1, first]
        # The instantaneous preference diagnoses swaps but never changes scoring.
        both = mask.all(1)
        gap = (swapped[both] - direct[both]).sum(1)
        switches[pair] = np.count_nonzero(np.diff(np.sign(gap[gap != 0])))
    return order, switches


def present_slots(example: Example) -> np.ndarray:
    """The slots with a player. What a prediction holds in the other ones is nobody."""
    present: np.ndarray = np.ones(4, bool)
    if example.player_slots is not None:
        present = np.array(example.player_slots)
        if (
            present.shape != (4,)
            or present.dtype != bool
            or example.teacher["player_smpl_valid"][:, ~present].any()
        ):
            raise ValueError("Teacher players must be inside the occupied slots")
    return present


def pa_errors(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Proper similarity fit to visible joints, independently per frame/player."""
    shape = valid.shape
    mask = valid.reshape(-1, 17)
    x, y = (
        np.where(mask[..., None], a.reshape(-1, 17, 3), 0.0).astype(np.float64)
        for a in (pred, truth)
    )
    n = mask.sum(1)[:, None, None].clip(min=1)
    x, y = ((a - a.sum(1, keepdims=True) / n) * mask[..., None] for a in (x, y))
    u, singular, vt = np.linalg.svd(x.swapaxes(-1, -2) @ y)
    sign = np.linalg.det(u @ vt)
    u[:, :, 2] *= sign[:, None]
    singular[:, 2] *= sign
    scale = singular.sum(1) / np.square(x).sum((1, 2)).clip(min=1e-15)
    error = distance((x @ (u @ vt)) * scale[:, None, None], y)
    use = mask & (n[:, :, 0] >= 3) & (singular[:, 1:2] > 1e-12)
    masked: np.ndarray = np.where(use, error, np.nan)
    return masked.reshape(shape)


def avg(values: np.ndarray) -> float | None:
    return float(values.mean()) if values.size else None


def distribution(name: str, errors: np.ndarray) -> Metrics:
    return {
        name: avg(errors),
        name + "_p90": float(np.percentile(errors, 90)) if errors.size else None,
    }


def reprojection(
    camera: PinholeCamera,
    pred: np.ndarray,
    truth: np.ndarray,
    valid: np.ndarray,
    name: str,
) -> Metrics:
    p, front = camera.project(pred)
    t, ok = camera.project(truth)
    keep = valid & front & ok
    return {
        name + "_px": avg(distance(p[keep], t[keep])),
        name + "_front_fraction": avg(keep[valid]),
    }


def ball_axes(
    camera: PinholeCamera, pred: np.ndarray, truth: np.ndarray, valid: np.ndarray
) -> Metrics:
    """Absolute errors in court height and optical-axis depth (not orthogonal)."""
    delta = (pred - truth)[valid]
    return dict(
        ball_height_m=avg(np.abs(delta[:, 2])),
        ball_depth_m=avg(np.abs(delta @ camera.rotation[2])),
    )


def motion_error(
    pred: np.ndarray, truth: np.ndarray, valid: np.ndarray
) -> float | None:
    """Subtract one mean residual per object, using only its valid times."""
    residual = np.where(valid[..., None], pred - truth, 0.0)
    count = valid.sum(0)
    offset = residual.sum(0) / np.maximum(count, 1)[..., None]
    return avg(np.linalg.norm(residual - offset, axis=-1)[valid & (count >= 2)])


def acceleration(
    pred: np.ndarray, truth: np.ndarray, valid: np.ndarray, name: str
) -> Metrics:
    """World-space acceleration, using the same consecutive triples on both sides."""
    keep = valid[:-2] & valid[1:-1] & valid[2:]
    p, t = (np.diff(x.astype(np.float64), n=2, axis=0)[keep] for x in (pred, truth))
    reference = avg(np.linalg.norm(t, axis=-1))
    return {
        name + "_accel_mm": avg(distance(p, t) * 1000),
        name + "_accel_ratio": float(np.linalg.norm(p, axis=-1).mean() / reference)
        if reference
        else None,
    }


def shake(e: Example, motion: Motion, valid: np.ndarray) -> float | None:
    """Mean length in px of the second difference in time of the 22 joints in the image.

    Only where all three times have a pose and the joint is before the camera.
    """
    points, front = e.camera().project(motion.relative + motion.pelvis[..., None, :])
    seen = front & valid[..., None]
    keep = seen[:-2] & seen[1:-1] & seen[2:]
    second = np.diff(np.where(seen[..., None], points, 0.0), n=2, axis=0)
    return avg(np.linalg.norm(second[keep], axis=-1))


def step_errors(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Errors of the change to the next frame, where both frames are valid."""
    keep = valid[:-1] & valid[1:]
    p, t = (np.diff(x.astype(np.float64), axis=0)[keep] for x in (pred, truth))
    return distance(p, t)


def ball_velocity(pred: Motion, truth: Motion, valid: np.ndarray) -> float | None:
    """Error in m/s of the change to the next frame, also across shots and bounces."""
    return avg(step_errors(pred.ball, truth.ball, valid) * 30)


def arm_motion(pred: Motion, truth: Motion, valid: np.ndarray) -> float | None:
    """Error in mm of the change to the next frame, for elbows and wrists.

    Relative to the pelvis, and only where both frames have a pose.
    """
    p, t = (m.relative[:, :, ARMS] for m in (pred, truth))
    return avg(step_errors(p, t, valid) * 1000)


def below_floor(motion: Motion, valid: np.ndarray) -> float | None:
    """Mean depth in mm of the 22 joints under z = 0. Those above it count as zero."""
    height = motion.relative[..., 2].astype(np.float64) + motion.pelvis[..., None, 2]
    return avg(np.maximum(0.0, -height)[valid] * 1000)


def score(
    example: Example, truth: Motion, prediction: Motion, *, development: bool = False
) -> Row:
    if not isinstance(example, Example):
        raise TypeError("3D metrics require a teacher")
    t = example.teacher
    valid = t["player_smpl_valid"]
    ball = t["ball_weight"].astype(bool)
    camera = example.camera()
    present = present_slots(example)
    order, changes = correspondence(prediction.pelvis, truth.pelvis, valid, present)
    p = prediction.ordered(order)
    speed = 30 * np.linalg.norm(np.diff(p.ball, axis=0), axis=-1)
    speed = speed[ball[1:] & ball[:-1]]
    joints = distance(p.relative, truth.relative).mean(-1) * 1000
    pelvis = distance(p.pelvis, truth.pelvis)
    # atan2 stays accurate for identical and near-identical rotations.
    delta: np.ndarray = p.rotation.astype(np.float64) @ truth.rotation.swapaxes(-1, -2)
    skew = delta - delta.swapaxes(-1, -2)
    sine = np.linalg.norm(skew[..., [2, 0, 1], [1, 2, 0]], axis=-1)
    angle = np.rad2deg(np.arctan2(sine, delta.trace(axis1=-2, axis2=-1) - 1))
    kp = t["player_kp_3d"]
    visible = t["player_kp_3d_vis"] & valid[..., None]
    coco: np.ndarray = distance(p.coco, kp) * 1000
    pa: np.ndarray = pa_errors(p.coco, kp, visible) * 1000

    def players(slots: np.ndarray) -> Metrics:
        if not slots.any():
            return {}
        use = valid & slots
        seen = visible & slots[:, None]
        keep_pa = seen & np.isfinite(pa)
        return {
            **acceleration(p.pelvis, truth.pelvis, use, "pelvis"),
            **acceleration(
                p.relative + p.pelvis[..., None, :],
                truth.relative + truth.pelvis[..., None, :],
                use,
                "smpl22",
            ),
            **distribution("pelvis_m", pelvis[use]),
            **distribution("mpjpe_mm", joints[use]),
            "orientation_deg": avg(angle[use]),
            "coco17_mm": avg(coco[seen]),
            "pa_coco17_mm": avg(pa[keep_pa]),
            "id_switches": float(changes[slots].sum()),
            "player_coverage": avg(valid[:, slots]),
            "coco17_coverage": avg(visible[:, slots]),
            "pa_coverage": avg(keep_pa[seen]),
            **reprojection(camera, p.pelvis, truth.pelvis, use, "pelvis"),
            **reprojection(camera, p.coco, kp, seen, "coco17"),
            **reprojection(
                camera,
                p.relative + p.pelvis[..., None, :],
                truth.relative + truth.pelvis[..., None, :],
                np.broadcast_to(use[..., None], p.relative.shape[:-1]),
                "smpl22",
            ),
        }

    matches = t["body_camera_matches"]
    metrics = {
        **distribution("ball_m", distance(p.ball, truth.ball)[ball]),
        "ball_coverage": avg(ball),
        "ball_max_mps": float(speed.max()) if speed.size else None,
        "ball_over_70_fraction": avg(speed > 70),
        **reprojection(camera, p.ball, truth.ball, ball, "ball"),
        **players(present),
    }
    if development and example.ball_2d is not None:
        metrics.update(ball_axes(camera, p.ball, truth.ball, ball))
    if development:
        metrics.update(
            ball_motion_m=motion_error(p.ball, truth.ball, ball),
            pelvis_motion_m=motion_error(p.pelvis, truth.pelvis, valid),
        )
    return dict(
        clip=example.row["clip"],
        camera=example.row["camera"],
        frames=example.frames,
        order=order,
        metrics=metrics,
        body_match=players(matches & present),
        body_other=players(~matches & present),
    )
