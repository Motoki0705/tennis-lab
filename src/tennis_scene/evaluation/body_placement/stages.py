"""Player-frame orientation stages in the native court frame."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.tennis_scene.motion_alignment.mesh_placement import interpolate_rotations
from src.tennis_scene.motion_alignment.temporal import (
    TemporalPlacementConfig,
    initial_placement,
)
from src.tennis_scene.pipeline.components.player_reconstruction import (
    PlacementTrace,
    ReconstructedPlayers,
)
from src.utils.geometry.matrices import SMPL_Y_UP_TO_COURT_Z_UP
from src.utils.geometry.triangulation import PointRejection

from .metrics import InputSupport, distribution
from .replay import PlacementClip


@dataclass(frozen=True)
class AngularMotion:
    step_rad: NDArray[np.float64]
    velocity_rad_s: NDArray[np.float64]
    acceleration_rad_s2: NDArray[np.float64]


def angular_motion(
    rotations: NDArray[np.float64],
    valid: NDArray[np.bool_],
    segment: NDArray[np.int64],
    fps: float,
) -> AngularMotion:
    """Compute principal SO(3) differences in one common spatial basis.

    Velocity at t uses the pair (t-1,t). Acceleration at t uses the triplet
    (t-1,t,t+1). Missing pairs and triplets stay NaN.
    """
    if (
        rotations.shape != (*valid.shape, 3, 3)
        or segment.shape != valid.shape
        or valid.ndim not in (1, 2)
        or not np.isfinite(fps)
        or fps <= 0
        or not np.isfinite(rotations[valid]).all()
    ):
        raise ValueError("Rotation, segment and validity axes or FPS are invalid")
    adjacent = (
        valid[..., 1:]
        & valid[..., :-1]
        & (segment[..., 1:] == segment[..., :-1])
        & (segment[..., 1:] >= 0)
    )
    left, right = (
        rotations[..., :-1, :, :][adjacent],
        rotations[..., 1:, :, :][adjacent],
    )
    velocity = np.full((*valid.shape, 3), np.nan)
    if len(left):
        relative = right @ left.swapaxes(-1, -2)
        velocity[..., 1:, :][adjacent] = (
            Rotation.from_matrix(relative).as_rotvec() * fps
        )
    acceleration = np.full_like(velocity, np.nan)
    acceleration[..., 1:-1, :] = np.diff(velocity[..., 1:, :], axis=-2) * fps
    return AngularMotion(
        np.linalg.norm(velocity, axis=-1) / fps, velocity, acceleration
    )


def _front_from_pair(
    joints: NDArray[np.floating],
    valid: NDArray[np.bool_],
    left: int,
    right: int,
) -> NDArray[np.float64]:
    # Right minus left points rightward anatomically. +Z cross that vector faces forward.
    axis = np.asarray(joints[..., right, :2] - joints[..., left, :2], dtype=np.float64)
    normal = axis[..., [1, 0]] * (-1.0, 1.0)
    width = np.linalg.norm(axis, axis=-1)
    supported = valid[..., left] & valid[..., right] & (width >= 0.08)
    return np.divide(
        normal,
        width[..., None],
        out=np.full_like(normal, np.nan),
        where=supported[..., None],
    )


@dataclass(frozen=True)
class TorsoDirection:
    pelvis_xy: NDArray[np.float64]
    chest_xy: NDArray[np.float64]
    labels_consistent: NDArray[np.bool_]


def torso_direction(
    joints: NDArray[np.floating], valid: NDArray[np.bool_]
) -> TorsoDirection:
    pelvis = _front_from_pair(joints, valid, 11, 12)
    chest = _front_from_pair(joints, valid, 5, 6)
    return TorsoDirection(pelvis, chest, np.sum(pelvis * chest, axis=-1) >= 0.5)


def face_signed_heading(
    joints: NDArray[np.floating],
    valid: NDArray[np.bool_],
    torso: TorsoDirection,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Orient the measured torso axis with nose minus ear midpoint.

    Requires both hips, shoulders, ears and the nose. The ear/nose offset
    must be at least 3 cm along the torso normal and within 60 degrees of
    its axis. Missing or ill-conditioned evidence yields NaN.
    """
    axis = torso.pelvis_xy + torso.chest_xy
    axis = np.divide(
        axis,
        np.linalg.norm(axis, axis=-1, keepdims=True),
        out=np.full_like(axis, np.nan),
        where=torso.labels_consistent[..., None],
    )
    nose = joints[..., 0, :2] - joints[..., 3:5, :2].mean(axis=-2)
    projection = np.sum(nose * axis, axis=-1)
    available = (
        torso.labels_consistent
        & valid[..., [0, 3, 4]].all(axis=-1)
        & (np.abs(projection) >= 0.03)
        & (np.abs(projection) >= 0.5 * np.linalg.norm(nose, axis=-1))
    )
    return np.where(
        available[..., None], axis * np.sign(projection[..., None]), np.nan
    ), available


def renderer_rotation(
    yaw_rad: NDArray[np.floating],
    encoded_rotvec: NDArray[np.floating],
    valid: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Decode the matrix used by smpl_vertices_to_court on accepted mesh rows."""
    result = np.full((*valid.shape, 3, 3), np.nan)
    if valid.any():
        result[valid] = (
            Rotation.from_euler("z", yaw_rad[valid, None]).as_matrix()
            @ SMPL_Y_UP_TO_COURT_Z_UP
            @ Rotation.from_rotvec(encoded_rotvec[valid]).as_matrix().transpose(0, 2, 1)
        )
    return result


def rotation_distance(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Relative SO(3) angle in radians, with unavailable rows left undefined."""
    mask = np.isfinite(a).all(axis=(-1, -2)) & np.isfinite(b).all(axis=(-1, -2))
    angle = np.full(mask.shape, np.nan)
    if mask.any():
        angle[mask] = Rotation.from_matrix(
            a[mask] @ b[mask].transpose(0, 2, 1)
        ).magnitude()
    return angle


class StageRecorder:
    """Collect compact diagnostics through the production per-player trace hook."""

    def __init__(
        self,
        clip: PlacementClip,
        support: InputSupport,
        config: TemporalPlacementConfig,
    ) -> None:
        self.clip = clip
        self.support = support
        self.config = clip.resolved_config(config)
        p, t = support.body_segment.shape
        skeleton = clip.people.skeleton
        grouped = clip.people.grouped
        observed = torso_direction(skeleton.positions, skeleton.valid)
        geometry, geometry_valid = face_signed_heading(
            skeleton.positions, skeleton.valid, observed
        )
        self.arrays: dict[str, NDArray[Any]] = {
            "player_ids": grouped.identities,
            "frame": np.arange(t, dtype=np.int64),
            "time_s": np.arange(t, dtype=np.float64) / clip.source.fps,
            "camera_ids": np.asarray(clip.source.camera_ids),
            "source_view": support.source_view,
            "body_segment_id": support.body_segment,
            "body_input_available": support.body_available,
            "id_observed": support.observed,
            "representative_observed": support.representative_observed,
            "sufficient_joints": support.sufficient_joints,
            "frame_ambiguous": clip.people.frame_ambiguous,
            "id_ambiguous": clip.people.id_ambiguous,
            "source_rows": clip.people.source_rows.swapaxes(1, 2),
            "observations_px": grouped.uv_px.swapaxes(1, 2),
            "observation_visibility": grouped.visibility.swapaxes(1, 2),
            "observation_confidence": grouped.confidence.swapaxes(1, 2),
            "triangulation_inliers": skeleton.inliers.swapaxes(1, 2),
            "triangulation_reprojection_px": skeleton.reprojection_px.swapaxes(1, 2),
            "measured_joints_court_m": np.where(
                skeleton.valid[..., None], skeleton.positions, np.nan
            ),
            "measured_joints_valid": skeleton.valid,
            "joint_weights": support.weights,
            "observed_pelvis_xy": observed.pelvis_xy,
            "observed_chest_xy": observed.chest_xy,
            "observed_lr_consistent": observed.labels_consistent,
            "geometry_heading_xy": geometry,
            "geometry_heading_valid": geometry_valid,
            "geometry_heading_agrees_with_labels": geometry_valid
            & (np.sum(geometry * observed.chest_xy, axis=-1) > 0),
            "source_root_body_to_court": np.full((p, t, 3, 3), np.nan),
            "source_local_body_pose_rad": np.full((p, t, 21, 3), np.nan, np.float32),
            "source_local_pose_max_step_rad": np.full((p, t), np.nan),
            "source_mesh_pelvis_xy": np.full((p, t, 2), np.nan),
            "source_mesh_chest_xy": np.full((p, t, 2), np.nan),
            "initial_yaw_correction_rad": np.full((p, t), np.nan),
            "initial_hip_position_court_m": np.full((p, t, 3), np.nan),
            "yaw_correction_rad": np.full((p, t), np.nan),
            "hip_position_court_m": np.full((p, t, 3), np.nan),
            "fitted_joints_court_m": np.full((p, t, 17, 3), np.nan),
            "final_root_body_to_court": np.full((p, t, 3, 3), np.nan),
            "fit_valid_before_gates": np.zeros((p, t), bool),
        }

    def __call__(self, player: int, trace: PlacementTrace) -> None:
        a = self.arrays
        body = self.clip.recovered.bodies[player]
        frames = trace.frames
        segment = self.support.body_segment[player]
        if (
            body.person_id != trace.identity
            or not np.array_equal(frames, np.flatnonzero(segment >= 0))
            or not np.array_equal(segment[frames], trace.segment_ids)
            or not np.array_equal(
                self.support.weights[player, frames], trace.target_weights
            )
        ):
            raise ValueError(
                "Production trace and frozen player/segment/support axes disagree"
            )
        camera = self.clip.cameras[self.support.source_view[player]]
        for segment_id, rec in enumerate(body.segments):
            covered = np.flatnonzero(segment == segment_id)
            incam = interpolate_rotations(
                rec.parameters.global_orient, rec.source_frames, covered
            )
            pose = interpolate_rotations(
                rec.parameters.body_pose, rec.source_frames, covered
            )
            a["source_root_body_to_court"][player, covered] = (
                camera.rotation.T @ Rotation.from_rotvec(incam).as_matrix()
            )
            a["source_local_body_pose_rad"][player, covered] = pose.reshape(-1, 21, 3)
            rotations = (
                Rotation.from_rotvec(pose.reshape(-1, 3))
                .as_matrix()
                .reshape(-1, 21, 3, 3)
            )
            step = rotation_distance(rotations[1:], rotations[:-1]).max(axis=1)
            a["source_local_pose_max_step_rad"][player, covered[1:]] = step

        if not len(frames):
            return
        reconstructed = (
            self.clip.people.skeleton.valid[player, frames].sum(axis=-1)
            >= self.config.min_joints
        )
        source_mesh = torso_direction(
            trace.joints_local,
            np.broadcast_to(reconstructed[:, None], trace.target_weights.shape),
        )
        a["source_mesh_pelvis_xy"][player, frames] = source_mesh.pelvis_xy
        a["source_mesh_chest_xy"][player, frames] = source_mesh.chest_xy

        if trace.scale is None:
            return
        yaw, hip, reason = initial_placement(
            trace.joints_local * trace.scale,
            trace.target_joints.astype(np.float64),
            trace.target_weights,
            self.config,
        )
        supported = (reason == 0) & reconstructed
        a["initial_yaw_correction_rad"][player, frames[supported]] = yaw[supported]
        a["initial_hip_position_court_m"][player, frames[supported]] = hip[supported]

        # Trace validity already includes the 12 m/s gate. A speed-rejected
        # row still has a finite pre-gate fitted transform for diagnosis.
        fitted = trace.valid | (trace.reasons == PointRejection.EXCESSIVE_SPEED)
        accepted = frames[fitted]
        if not len(accepted):
            return
        a["fit_valid_before_gates"][player, accepted] = True
        correction = trace.yaw_correction[fitted]
        position = trace.hip_position[fitted]
        rotation = Rotation.from_euler("z", correction[:, None]).as_matrix()
        a["yaw_correction_rad"][player, accepted] = correction
        a["hip_position_court_m"][player, accepted] = position
        a["final_root_body_to_court"][player, accepted] = (
            rotation @ a["source_root_body_to_court"][player, accepted]
        )
        a["fitted_joints_court_m"][player, accepted] = (
            trace.scale * (trace.joints_local[fitted] @ rotation.transpose(0, 2, 1))
            + position[:, None, :]
        )

    def finish(self, placed: ReconstructedPlayers) -> dict[str, NDArray[Any]]:
        a = self.arrays
        body = self.support.body_available
        segment = self.support.body_segment
        boundary = np.zeros_like(body)
        boundary[:, 0] = body[:, 0]
        boundary[:, 1:] = segment[:, 1:] != segment[:, :-1]
        fitted = a["fit_valid_before_gates"]
        fitted_torso = torso_direction(
            a["fitted_joints_court_m"],
            np.broadcast_to(fitted[..., None], a["joint_weights"].shape),
        )
        rendered = renderer_rotation(
            placed.yaw, placed.global_orient, placed.smpl_valid
        )
        a.update(
            {
                "body_segment_boundary": boundary,
                "fit_interval_boundary": np.diff(
                    np.pad(fitted, ((0, 0), (1, 0))), axis=1
                )
                | boundary,
                "fitted_mesh_pelvis_xy": fitted_torso.pelvis_xy,
                "fitted_mesh_chest_xy": fitted_torso.chest_xy,
                "root_position_court_m": np.where(
                    placed.root_valid[..., None], placed.position, np.nan
                ),
                "published_yaw_rad": np.where(placed.heading_valid, placed.yaw, np.nan),
                "root_valid": placed.root_valid.copy(),
                "heading_valid": placed.heading_valid.copy(),
                "mesh_valid": placed.smpl_valid.copy(),
                "root_reason": placed.root_reasons.copy(),
                "mesh_reprojection_px": np.where(
                    fitted, placed.mesh_reprojection_px, np.nan
                ),
                "mesh_rejected_by_reprojection": placed.heading_valid
                & ~placed.smpl_valid,
                "renderer_root_body_to_court": rendered,
                "renderer_contract_delta_rad": rotation_distance(
                    rendered, a["final_root_body_to_court"]
                ),
            }
        )
        for name, rotation, valid in (
            ("source", a["source_root_body_to_court"], body),
            ("fit", a["final_root_body_to_court"], fitted),
            ("final", a["final_root_body_to_court"], placed.root_valid),
        ):
            motion = angular_motion(rotation, valid, segment, self.clip.source.fps)
            a[f"{name}_step_rad"] = motion.step_rad
            a[f"{name}_angular_velocity_court_rad_s"] = motion.velocity_rad_s
            a[f"{name}_angular_acceleration_court_rad_s2"] = motion.acceleration_rad_s2
            a[f"{name}_angular_velocity_z_rad_s"] = motion.velocity_rad_s[..., 2]
            a[f"{name}_angular_velocity_horizontal_rad_s"] = np.linalg.norm(
                motion.velocity_rad_s[..., :2], axis=-1
            )
            a[f"{name}_angular_acceleration_z_rad_s2"] = motion.acceleration_rad_s2[
                ..., 2
            ]
            a[f"{name}_angular_acceleration_horizontal_rad_s2"] = np.linalg.norm(
                motion.acceleration_rad_s2[..., :2], axis=-1
            )
        return a


def motion_summary(
    trace: dict[str, NDArray[Any]],
    *,
    additional_boundary: NDArray[np.bool_] | None = None,
) -> dict[str, Any]:
    """Summarize changes away from and near supported interval boundaries."""
    boundary = trace["fit_interval_boundary"].copy()
    if additional_boundary is not None:
        if additional_boundary.shape != boundary.shape:
            raise ValueError("Boundary mask must match the player-frame axes")
        boundary |= additional_boundary
    near = boundary.copy()
    for offset in (1, 2):
        near[:, offset:] |= boundary[:, :-offset]
        near[:, :-offset] |= boundary[:, offset:]
    step = np.full(near.shape, np.nan)
    step[:, 1:] = np.linalg.norm(
        np.diff(trace["root_position_court_m"], axis=1), axis=-1
    )
    # Cross-boundary adjacent deltas are diagnostic only. They never enter
    # the angular velocity or acceleration stencils.
    raw_angle = np.full(near.shape, np.nan)
    raw_angle[:, 1:] = rotation_distance(
        trace["final_root_body_to_court"][:, 1:],
        trace["final_root_body_to_court"][:, :-1],
    )
    raw_angle[~trace["root_valid"]] = np.nan
    raw_angle[:, 1:][~trace["root_valid"][:, :-1]] = np.nan
    values = {
        "root_displacement_m": step,
        "adjacent_final_root_angle_rad": raw_angle,
        "final_step_rad": trace["final_step_rad"],
        "final_angular_acceleration_z_abs_rad_s2": np.abs(
            trace["final_angular_acceleration_z_rad_s2"]
        ),
        "final_angular_acceleration_horizontal_rad_s2": trace[
            "final_angular_acceleration_horizontal_rad_s2"
        ],
        "torso_gate_max_reprojection_px": trace["mesh_reprojection_px"],
    }
    return {
        name: {
            key: distribution(value[cohort & np.isfinite(value)])
            for key, value in values.items()
        }
        for name, cohort in (("near_boundary_2_frames", near), ("interior", ~near))
    }
