"""Place recovered player bodies using triangulated skeletons."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.tennis_scene.motion_alignment.mesh_placement import (
    CanonicalBody,
    PlacedBody,
    canonicalize_incam_body,
    interpolate_rotations,
    place_canonical_body,
)
from src.tennis_scene.motion_alignment.temporal import (
    PlacementRejection,
    PlacementUnavailable,
    TemporalPlacementConfig,
    fit_held_boundary,
    fit_supported_track,
)
from src.tennis_scene.motion_alignment.temporal_objective import principal_yaw
from src.tennis_scene.pipeline.components.body.gvhmr import GVHMROutput, RecoveredBody
from src.tennis_scene.pipeline.components.body.gvhmr_refit import (
    fit_flip_window,
    flip_refit_windows,
)
from src.tennis_scene.pipeline.components.body.types import (
    BodyGeometry,
    BodyParameters,
)
from src.tennis_scene.pipeline.components.people import triangulation
from src.tennis_scene.pipeline.observation_types import (
    GroupedObservations,
    ObjectObservations,
)
from src.utils.geometry.matrices import SMPL_Y_UP_TO_COURT_Z_UP
from src.utils.geometry.triangulation import (
    PinholeCamera,
    PointRejection,
    TriangulatedPoints,
    reject_excessive_speed,
)

# COCO17 shoulders and hips, the joints measured by the mesh gate.
_TORSO_JOINTS = [5, 6, 11, 12]


class BodyGeometryModel(Protocol):
    @property
    def root_regressor(self) -> NDArray[np.float64]: ...
    def reconstruct(self, parameters: BodyParameters) -> BodyGeometry: ...
    def unload(self) -> None: ...


@dataclass(frozen=True)
class PlacementTrace:
    """Canonical body inputs and the fitted object transform for one identity.

    ``frames`` lists every frame covered by a recovered GVHMR segment. The
    arrays are indexed by that list. Holds outside those segments are recorded
    in the placement diagnostics.

    ``vertices_local`` is ``u_t = R_body,t @ v_t + root_from_hip_t``: the posed
    body at unit scale, hip-centered and court-oriented.  It is populated for
    every frame where body geometry was reconstructed, including frames whose
    placement was rejected; frames without a reconstructed body are zero.
    ``joints_local`` follows the same rule.  The public transform is
    ``world = hip_position + scale * Rz(yaw_correction) @ u_t``; callers must
    gate on ``valid`` and never interpolate across invalid frames.

    ``target_joints`` marks triangulation missing values with NaN, and
    ``target_weights`` is 0 there.  Consumers must gate on ``target_weights``
    and never treat NaN as a coordinate.
    ``hip_position``/``yaw_correction`` include any accepted local refit.
    Frames rejected by the fit (101-105) are 0; the excessive-speed gate changes only
    ``valid``/``reasons``.  Those are the final root validity for this identity:
    0 is accepted, 6 is excessive speed, and 101-105 are ``PlacementRejection``
    values.
    """

    identity: int
    frames: NDArray[np.int64]  # (F,) frames covered by recovered segments
    segment_ids: NDArray[np.int64]  # (F,) GVHMR segment ID
    segment_camera_ids: tuple[str, ...]  # segment ID -> GVHMR camera
    vertices_local: NDArray[np.float32]  # (F,V,3) u_t, zero without a body
    joints_local: NDArray[np.float64]  # (F,17,3) J_src
    target_joints: NDArray[np.float32]  # (F,17,3) triangulated COCO17, NaN invalid
    target_weights: NDArray[np.float64]  # (F,17) placement_weights
    scale: float | None
    hip_position: NDArray[np.float64]  # (F,3) q_t, zero on rejected frames
    yaw_correction: NDArray[np.float64]  # (F,) psi_t, zero on rejected frames
    valid: NDArray[np.bool_]  # (F,)
    reasons: NDArray[np.uint8]  # (F,) final root rejection code


@dataclass(frozen=True)
class _PlayerPlacement(PlacementTrace):
    """A ``PlacementTrace`` plus the production-only arrays for one player."""

    source_camera: str
    segment_diagnostics: tuple[dict[str, Any], ...]
    player_diagnostics: dict[str, Any] | None
    betas: NDArray[np.float32]
    poses: NDArray[np.float32]
    position: NDArray[np.float32]  # fitted placement after the speed gate
    yaw: NDArray[np.float32]  # placed body yaw
    root_valid: NDArray[np.bool_]
    root_reasons: NDArray[np.uint8]
    heading_valid: NDArray[np.bool_]
    global_orient: NDArray[np.float32]
    error: NDArray[np.float64]  # reprojection residual, inf behind a camera
    camera_errors: NDArray[np.float64] | None  # (T,C), -inf without torso inliers
    vertices: NDArray[np.float32] | None  # (T,V,3) placed local vertices
    canonical: CanonicalBody | None = None  # retained only for the post-gate refit


def _readonly_trace_snapshot(placement: PlacementTrace) -> PlacementTrace:
    data: dict[str, Any] = {}
    for field in fields(PlacementTrace):
        value = getattr(placement, field.name)
        if isinstance(value, np.ndarray):
            value = value.copy()
            value.setflags(write=False)
        data[field.name] = value
    return PlacementTrace(**data)


@dataclass(frozen=True)
class ReconstructedPlayers:
    position: NDArray[np.float32]
    yaw: NDArray[np.float32]
    root_valid: NDArray[np.bool_]
    heading_valid: NDArray[np.bool_]
    smpl_valid: NDArray[np.bool_]
    body_pose: NDArray[np.float32]
    global_orient: NDArray[np.float32]
    betas: NDArray[np.float32]
    vertices_local: NDArray[np.float32] | None
    root_reasons: NDArray[np.uint8]
    mesh_reprojection_px: NDArray[np.float32]
    diagnostics: dict[str, Any]


def trace_player_placement(
    recovered_person: RecoveredBody,
    skeleton: triangulation.PlayerSkeleton,
    grouped: GroupedObservations,
    cameras: tuple[PinholeCamera, ...],
    *,
    player: int,
    body: BodyGeometryModel,
    fps: float,
    reprojection_px: float,
    placement_config: TemporalPlacementConfig,
) -> PlacementTrace:
    """Return the canonical body and accepted placement for one identity.

    This is the pure per-player placement computation behind
    ``reconstruct_player_bodies``.  ``player`` indexes ``grouped`` and
    ``skeleton``; ``recovered_person.person_id`` must match that identity.  It
    uses the production mesh gate at ``reprojection_px`` in native pixels to
    decide local refits without mutating the observations or unloading the body
    model. ``valid`` and ``reasons`` include the existing
    excessive-speed rejection, so they match
    ``ReconstructedPlayers.root_valid``/``root_reasons`` on ``frames``.
    """
    placement, _, _ = _place_player(
        recovered_person,
        skeleton,
        grouped,
        cameras,
        player=player,
        body=body,
        fps=fps,
        reprojection_px=reprojection_px,
        placement_config=placement_config,
    )
    return placement


def _empty_player_placement(
    identity: int,
    frames: int,
    source_camera: str,
    segment_diagnostics: tuple[dict[str, Any], ...],
    betas: NDArray[np.float32],
    poses: NDArray[np.float32],
) -> _PlayerPlacement:
    """An identity with no recovered GVHMR segment contributes no placement."""
    return _PlayerPlacement(
        identity,
        np.zeros(0, np.int64),
        np.zeros(0, np.int64),
        (),
        np.zeros((0, 0, 3), np.float32),
        np.zeros((0, 17, 3), np.float64),
        np.zeros((0, 17, 3), np.float32),
        np.zeros((0, 17), np.float64),
        None,
        np.zeros((0, 3), np.float64),
        np.zeros(0, np.float64),
        np.zeros(0, bool),
        np.zeros(0, np.uint8),
        source_camera,
        segment_diagnostics,
        None,
        betas,
        poses,
        np.zeros((frames, 3), np.float32),
        np.zeros(frames, np.float32),
        np.zeros(frames, bool),
        np.ones(frames, np.uint8),
        np.zeros(frames, bool),
        np.zeros((frames, 3), np.float32),
        np.zeros(frames, np.float64),
        None,
        None,
    )


def _gvhmr_boundary_sources(
    recovered_person: RecoveredBody,
    saved_segments: NDArray[np.int64],
    eligible: NDArray[np.bool_],
) -> dict[int, tuple[int, int]]:
    """Map an eligible frame to its unique adjacent saved segment and sample."""
    candidates: defaultdict[int, list[tuple[int, int]]] = defaultdict(list)
    for segment_id, segment in enumerate(recovered_person.segments):
        start, last = int(segment.source_frames[0]), int(segment.source_frames[-1])
        for frame, source in ((start - 1, start), (last + 1, last)):
            if (
                0 <= frame < len(saved_segments)
                and saved_segments[frame] < 0
                and eligible[frame]
            ):
                candidates[frame].append((segment_id, source))
    return {
        frame: edges[0] for frame, edges in sorted(candidates.items()) if len(edges) == 1
    }


def _camera_residual_record(
    residuals: NDArray[np.float64], cameras: tuple[PinholeCamera, ...]
) -> dict[str, float | None]:
    return {
        camera.camera_id: float(px) if np.isfinite(px) else None
        for camera, px in zip(cameras, residuals, strict=True)
        if px != -np.inf
    }


def _torso_reprojection_errors(
    joints_court: NDArray[np.float32],
    selected: NDArray[np.int64],
    skeleton: triangulation.PlayerSkeleton,
    grouped: GroupedObservations,
    cameras: tuple[PinholeCamera, ...],
    player: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return each frame's worst torso error and the errors per view.

    A view without a torso inlier is ``-inf``. A frame without one in any view
    has nothing to measure, so its error is ``inf`` and cannot pass the gate.
    """
    camera_errors = np.full((len(selected), len(cameras)), -np.inf)
    for v, camera in enumerate(cameras):
        projected, front = camera.project(joints_court)
        visible = skeleton.inliers[player, v, selected].copy()
        torso = np.zeros_like(visible)
        torso[:, _TORSO_JOINTS] = True
        visible &= torso
        residual = np.linalg.norm(
            projected - grouped.uv_px[player, v, selected], axis=-1
        )
        maximum = np.where(visible, np.where(front, residual, np.inf), 0).max(-1)
        camera_errors[:, v] = np.where(visible.any(-1), maximum, -np.inf)
    errors = camera_errors.max(-1)
    return np.where(errors == -np.inf, np.inf, errors), camera_errors


def _root_speed_gate(
    position: NDArray[np.float32],
    valid: NDArray[np.bool_],
    reasons: NDArray[np.uint8],
    num_views: int,
    fps: float,
) -> TriangulatedPoints:
    return reject_excessive_speed(
        TriangulatedPoints(
            position,
            valid,
            reasons,
            np.zeros((num_views, len(valid)), bool),
            np.zeros((num_views, len(valid)), np.float32),
        ),
        fps=fps,
        max_speed_mps=12.0,
    )


def _fit_player(
    recovered_person: RecoveredBody,
    skeleton: triangulation.PlayerSkeleton,
    grouped: GroupedObservations,
    cameras: tuple[PinholeCamera, ...],
    *,
    player: int,
    body: BodyGeometryModel,
    fps: float,
    placement_config: TemporalPlacementConfig,
) -> _PlayerPlacement:
    """Fit one identity and retain the geometry needed by the placement gates."""
    identity = int(grouped.identities[player])
    if int(recovered_person.person_id) != identity:
        raise ValueError("Recovered body does not match grouped identity")
    # Grouping zero-fills pixels below its threshold. A 3D pose made with a lower
    # threshold would compare the body with those zeros in the mesh gate.
    unseen = int((skeleton.inliers[player] & ~grouped.visibility[player]).sum())
    if unseen:
        raise ValueError(
            f"Player {identity}: the 3D pose uses {unseen} joint observation(s) outside the image or below the 2D visibility threshold"
        )
    frames = int(grouped.raw_indices.shape[2])
    view = tuple(c.camera_id for c in cameras).index(recovered_person.camera_id)
    segments = recovered_person.segments
    segment_diagnostics = tuple(
        {
            "identity": identity,
            "camera_id": recovered_person.camera_id,
            "start_frame": int(segment.source_frames[0]),
            "end_frame": int(segment.source_frames[-1]) + 1,
            "observed_samples": segment.observed_samples,
        }
        for segment in segments
    )
    segment_camera_ids = tuple(recovered_person.camera_id for _ in segments)
    betas: NDArray[np.float32] = np.zeros(10, np.float32)
    poses: NDArray[np.float32] = np.zeros((frames, 63), np.float32)
    if not segments:
        return _empty_player_placement(
            identity,
            frames,
            recovered_person.camera_id,
            segment_diagnostics,
            betas,
            poses,
        )
    betas[:] = np.average(
        np.stack([segment.parameters.betas.mean(0) for segment in segments]),
        axis=0,
        weights=[segment.observed_samples for segment in segments],
    )
    local_joints: NDArray[np.float64] = np.zeros((frames, 17, 3), np.float64)
    offsets: NDArray[np.float64] = np.zeros((frames, 3), np.float64)
    rotations: NDArray[np.float64] = np.zeros((frames, 3, 3), np.float64)
    saved_segments: NDArray[np.int64] = np.full(frames, -1, np.int64)
    for segment_id, segment in enumerate(segments):
        start, last = segment.source_frames[[0, -1]]
        saved_segments[start : last + 1] = segment_id
    boundary_hold = placement_config.gvhmr_boundary_hold == "fixed_endpoint"
    weights = placement_weights(skeleton, grouped, player, placement_config)
    target = np.asarray(skeleton.positions[player], np.float64)

    def canonicalize(parameters: BodyParameters) -> CanonicalBody:
        geometry = body.reconstruct(parameters)
        return canonicalize_incam_body(
            geometry.vertices,
            geometry.coco17,
            parameters.global_orient,
            cameras[view],
            body.root_regressor,
        )

    canonical_vertices: NDArray[np.float32] | None = None
    enough_joints = skeleton.valid[player].sum(-1) >= placement_config.min_joints
    for segment_id, segment in enumerate(segments):
        source, params = segment.source_frames, segment.parameters
        dense_frames = np.flatnonzero((saved_segments == segment_id) & enough_joints)
        for offset in range(0, len(dense_frames), 32):
            selected = dense_frames[offset : offset + 32]
            dense_params = type(params)(
                interpolate_rotations(params.body_pose, source, selected),
                interpolate_rotations(params.global_orient, source, selected),
                np.repeat(betas[None], len(selected), axis=0),
                np.stack(
                    [
                        np.interp(selected, source, params.transl[:, c])
                        for c in range(3)
                    ],
                    -1,
                ).astype(np.float32),
            )
            canonical = canonicalize(dense_params)
            if canonical_vertices is None:
                canonical_vertices = np.zeros(
                    (frames, canonical.vertices.shape[1], 3), np.float32
                )
            canonical_vertices[selected] = canonical.vertices
            (
                local_joints[selected],
                offsets[selected],
                rotations[selected],
            ) = (
                canonical.joints,
                canonical.root_from_hip,
                canonical.rotation,
            )
            # SceneResult stores the 21 joints shared by SMPL and SMPL-X.
            # Geometry above consumes the full native pose, including SMPL's hands.
            poses[selected] = dense_params.body_pose[:, : poses.shape[1]]
    fitted = fit_supported_track(
        local_joints,
        target,
        weights,
        saved_segments,
        fps=fps,
        config=placement_config,
        source_rotations=rotations,
    )
    player_diagnostics = {
        "scale": fitted.scale,
        "scale_pairs": fitted.scale_pairs,
        "intervals": fitted.intervals,
        "weighted_joint_frames": int((weights > 0).sum()),
        "rejection_counts": {
            str(int(code)): int((fitted.reasons == code).sum())
            for code in np.unique(fitted.reasons)
        },
    }
    position: NDArray[np.float32] = np.zeros((frames, 3), np.float32)
    yaw: NDArray[np.float32] = np.zeros(frames, np.float32)
    root_valid: NDArray[np.bool_] = np.zeros(frames, bool)
    heading_valid: NDArray[np.bool_] = np.zeros(frames, bool)
    orient: NDArray[np.float32] = np.zeros((frames, 3), np.float32)
    error: NDArray[np.float64] = np.zeros(frames, np.float64)
    camera_errors = (
        np.full((frames, len(cameras)), -np.inf)
        if (placement_config.exclude_single_outlier_view and len(cameras) >= 3)
        or placement_config.gvhmr_flip_refit_seed_deg is not None
        else None
    )
    roots_reason = fitted.reasons.copy()
    placed_vertices = (
        None if canonical_vertices is None else np.zeros_like(canonical_vertices)
    )

    def store_placement(
        selected: NDArray[np.int64],
        placed: PlacedBody,
        hold_residuals: dict[str, float | None] | None = None,
    ) -> None:
        errors, per_view = _torso_reprojection_errors(
            placed.joints_court, selected, skeleton, grouped, cameras, player
        )
        if camera_errors is not None:
            camera_errors[selected] = per_view
        if hold_residuals is not None:
            hold_residuals.update(_camera_residual_record(per_view[0], cameras))
        root_valid[selected] = True
        roots_reason[selected] = 0
        heading_valid[selected] = placed.heading_valid
        position[selected] = placed.position
        yaw[selected] = placed.yaw
        error[selected] = errors
        orient[selected] = placed.global_orient
        assert placed_vertices is not None
        placed_vertices[selected] = placed.vertices_local

    def speed_gate() -> TriangulatedPoints:
        return _root_speed_gate(position, root_valid, roots_reason, len(cameras), fps)

    accepted_frames = np.flatnonzero(fitted.valid)
    scale = fitted.scale
    if scale is not None and canonical_vertices is not None:
        for offset in range(0, len(accepted_frames), 32):
            selected = accepted_frames[offset : offset + 32]
            canonical = CanonicalBody(
                canonical_vertices[selected],
                local_joints[selected],
                offsets[selected],
                rotations[selected],
            )
            store_placement(
                selected,
                place_canonical_body(
                    canonical, fitted.hip_position[selected],
                    fitted.yaw_correction[selected], scale,
                ),
            )
    traced = speed_gate()
    position, root_valid, roots_reason = traced.positions, traced.valid, traced.reasons

    if boundary_hold:
        eligible = (grouped.raw_indices[player] >= 0).any(axis=0) & (
            (weights > 0).sum(-1) >= placement_config.min_joints
        )
        holds = _gvhmr_boundary_sources(recovered_person, saved_segments, eligible)
        hold_diagnostics: list[dict[str, Any]] = []
        for frame, (segment_id, source_frame) in holds.items():
            segment = segments[segment_id]
            source_row = int(np.searchsorted(segment.source_frames, source_frame))
            params = segment.parameters
            hold: dict[str, Any] = {
                "frame": frame,
                "segment_id": segment_id,
                "source_frame": source_frame,
                "source_betas": params.betas[source_row].tolist(),
                "torso_reprojection_px": {},
            }
            hold_diagnostics.append(hold)
            if scale is None or not root_valid[source_frame]:
                hold["fit_status"] = "anchor_unavailable"
                continue
            source_slice = slice(source_row, source_row + 1)
            held_params = BodyParameters(
                params.body_pose[source_slice],
                params.global_orient[source_slice],
                params.betas[source_slice],
                params.transl[source_slice],
            )
            canonical = canonicalize(held_params)
            selected = np.array([frame], np.int64)
            try:
                hip, correction = fit_held_boundary(
                    canonical.joints, target[selected], weights[selected],
                    scale=scale, fps=fps, config=placement_config,
                    source_rotation=canonical.rotation,
                    endpoint_hip=fitted.hip_position[source_frame],
                    endpoint_yaw=float(fitted.yaw_correction[source_frame]),
                )
            except PlacementUnavailable as exc:
                roots_reason[frame] = int(exc.reason)
                hold.update(fit_status="rejected", fit_reason=exc.reason.name)
                continue
            hold["fit_status"] = "ok"
            store_placement(
                selected, place_canonical_body(canonical, hip, correction, scale),
                hold["torso_reprojection_px"],
            )
            poses[frame] = held_params.body_pose[0, : poses.shape[1]]
        if holds:
            player_diagnostics["gvhmr_boundary_holds"] = hold_diagnostics
            # A fast edge can reject a hold, but the saved track was already
            # gated. Write back speed decisions only for the new frame slots.
            gated = speed_gate()
            held_frames = np.fromiter(holds, dtype=np.int64)
            position[held_frames] = gated.positions[held_frames]
            root_valid[held_frames] = gated.valid[held_frames]
            roots_reason[held_frames] = gated.reasons[held_frames]
    # The public trace uses the frozen segment axis. Holds are placement diagnostics.
    trace_frames = np.flatnonzero(saved_segments >= 0).astype(np.int64, copy=False)
    target_joints = np.where(
        skeleton.valid[player, trace_frames, :, None],
        skeleton.positions[player, trace_frames],
        np.nan,
    ).astype(np.float32)
    if canonical_vertices is None:
        vertices_local: NDArray[np.float32] = np.zeros(
            (len(trace_frames), 0, 3), np.float32
        )
    else:
        vertices_local = (
            np.einsum(
                "tij,tvj->tvi",
                rotations[trace_frames],
                canonical_vertices[trace_frames].astype(np.float64),
            )
            + offsets[trace_frames, None, :]
        ).astype(np.float32)
    canonical_for_refit = (
        CanonicalBody(canonical_vertices, local_joints, offsets, rotations)
        if placement_config.gvhmr_flip_refit_seed_deg is not None
        and canonical_vertices is not None
        else None
    )
    return _PlayerPlacement(
        identity,
        trace_frames,
        saved_segments[trace_frames].copy(),
        segment_camera_ids,
        vertices_local,
        local_joints[trace_frames].copy(),
        target_joints,
        weights[trace_frames].copy(),
        fitted.scale,
        fitted.hip_position[trace_frames].copy(),
        fitted.yaw_correction[trace_frames].copy(),
        root_valid[trace_frames].copy(),
        roots_reason[trace_frames].copy(),
        recovered_person.camera_id,
        segment_diagnostics,
        player_diagnostics,
        betas,
        poses,
        position,
        yaw,
        root_valid,
        roots_reason,
        heading_valid,
        orient,
        error,
        camera_errors,
        placed_vertices,
        canonical_for_refit,
    )


def _outlier_view_heading_rejections(
    placement: _PlayerPlacement,
    original_mesh: NDArray[np.bool_],
    candidates: NDArray[np.intp],
    window_frames: int,
    max_deg: float,
) -> dict[int, dict[str, Any]]:
    if not candidates.size:
        return {}
    measured = original_mesh.copy()
    measured[candidates] = True
    # Decode SceneResult's compensation, then project the neutral SMPL +Z
    # axis onto court XY with the same heading support as the scorer.
    compensation = Rotation.from_rotvec(placement.global_orient[measured]).as_matrix()
    rotation = (
        Rotation.from_euler("z", placement.yaw[measured, None]).as_matrix()
        @ SMPL_Y_UP_TO_COURT_Z_UP
        @ compensation.swapaxes(-1, -2)
    )
    front_xy = rotation[:, :2, 2]
    heading = np.full(original_mesh.shape, np.nan)
    heading[measured] = np.where(
        np.linalg.norm(front_xy, axis=-1) >= 0.10,
        np.rad2deg(np.arctan2(front_xy[:, 1], front_xy[:, 0])),
        np.nan,
    )
    anchors = np.flatnonzero(original_mesh & np.isfinite(heading))
    rejected: dict[int, dict[str, Any]] = {}
    for frame_index in candidates:
        frame = int(frame_index)
        right = int(np.searchsorted(anchors, frame))
        previous = int(anchors[right - 1]) if right > 0 else None
        following = int(anchors[right]) if right < len(anchors) else None
        if previous is not None and frame - previous > window_frames:
            previous = None
        if following is not None and following - frame > window_frames:
            following = None

        difference = None
        if not np.isfinite(heading[frame]):
            reason = "heading_unavailable"
        elif previous is None and following is None:
            reason = "no_original_mesh_heading_in_window"
        else:
            if previous is not None and following is not None:
                arc = (heading[following] - heading[previous] + 180) % 360 - 180
                expected = heading[previous] + arc * (frame - previous) / (
                    following - previous
                )
            elif previous is not None:
                expected = heading[previous]
            else:
                assert following is not None
                expected = heading[following]
            difference = float(abs((heading[frame] - expected + 180) % 360 - 180))
            if difference <= max_deg:
                continue
            reason = "heading_difference_exceeded"
        rejected[frame] = {
            "reason": reason,
            "difference_deg": difference,
            "previous_frame": previous,
            "next_frame": following,
        }
    return rejected


def _mesh_reprojection_errors(
    placement: _PlayerPlacement,
    cameras: tuple[PinholeCamera, ...],
    reprojection_px: float,
    config: TemporalPlacementConfig,
    *,
    anchor_mesh: NDArray[np.bool_] | None = None,
    target_rows: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    camera_errors = placement.camera_errors
    if camera_errors is None or not config.exclude_single_outlier_view or len(cameras) < 3:
        return placement.error
    diagnostics = placement.player_diagnostics
    assert diagnostics is not None
    over = camera_errors > reprojection_px
    # A nonfinite observation error (NaN) still fails the original gate.
    can_exclude = (
        (placement.error > reprojection_px)
        & ((camera_errors != -np.inf).sum(-1) >= 3)
        & (over.sum(-1) == 1)
    )
    if target_rows is not None:
        can_exclude &= target_rows
    excluded_frames = np.flatnonzero(can_exclude)
    excluded_views = over[excluded_frames].argmax(-1)
    error = placement.error.copy()
    error[excluded_frames] = np.where(
        over[excluded_frames], -np.inf, camera_errors[excluded_frames]
    ).max(-1)
    rejected: dict[int, dict[str, Any]] = {}
    window = config.outlier_view_heading_window_frames
    max_deg = config.outlier_view_heading_max_deg
    if window is not None and max_deg is not None and excluded_frames.size:
        has_heading = placement.root_valid & placement.heading_valid
        normal_mesh = has_heading & (placement.error <= reprojection_px)
        # A hold can require the outlier check. Anchor headings still come
        # from the normally accepted rows on the saved segment axis.
        if anchor_mesh is None:
            original_mesh = np.zeros_like(normal_mesh)
            original_mesh[placement.frames] = normal_mesh[placement.frames]
        else:
            original_mesh = anchor_mesh
        candidates = has_heading & can_exclude & (error <= reprojection_px) & ~normal_mesh
        rejected = _outlier_view_heading_rejections(
            placement, original_mesh, np.flatnonzero(candidates), window, max_deg
        )
        if rejected:
            frames = list(rejected)
            error[frames] = placement.error[frames]
            diagnostics["mesh_reprojection_heading_rejections"] = {
                str(frame): detail for frame, detail in rejected.items()
            }
    diagnostics["mesh_reprojection_excluded_camera"] = {
        str(frame): cameras[view].camera_id
        for frame, view in zip(excluded_frames, excluded_views, strict=True)
        if int(frame) not in rejected
    }
    return error


@dataclass(frozen=True)
class _FlipRefit:
    span: slice
    placed: PlacedBody
    hip_position: NDArray[np.float64]
    yaw_correction: NDArray[np.float64]
    error: NDArray[np.float64]
    diagnostics: dict[str, Any]


def _post_gate_flip_refits(
    placement: _PlayerPlacement,
    mesh_valid: NDArray[np.bool_],
    skeleton: triangulation.PlayerSkeleton,
    grouped: GroupedObservations,
    cameras: tuple[PinholeCamera, ...],
    player: int,
    fps: float,
    reprojection_px: float,
    config: TemporalPlacementConfig,
) -> list[_FlipRefit]:
    """Fit against the original placement and accept entire windows."""
    diagnostics = placement.player_diagnostics
    assert diagnostics is not None
    reports: list[dict[str, Any]] = []
    diagnostics["gvhmr_flip_refits"] = reports
    canonical, scale = placement.canonical, placement.scale
    if canonical is None or scale is None:
        return []
    camera_errors = placement.camera_errors
    assert camera_errors is not None

    segments: NDArray[np.int64] = np.full(len(mesh_valid), -1, np.int64)
    segments[placement.frames] = placement.segment_ids
    previous: NDArray[np.float64] = np.zeros((len(mesh_valid), 4), np.float64)
    previous[placement.frames, 0] = placement.yaw_correction
    previous[placement.frames, 1:] = placement.hip_position
    weights = np.zeros(canonical.joints.shape[:2], np.float64)
    weights[placement.frames] = placement.target_weights
    original_anchors = mesh_valid & (segments >= 0) & (placement.error <= reprojection_px)
    updates: list[_FlipRefit] = []
    for window in flip_refit_windows(mesh_valid, segments, previous[:, 0], canonical.rotation, config):
        start, stop = window.start, window.stop
        span = slice(start, stop)
        before = np.rad2deg(principal_yaw(previous[span, 0]))
        frames: list[dict[str, Any]] = [
            {
                "frame": frame,
                "psi_before_deg": float(psi),
                "psi_trial_deg": None,
                "psi_after_deg": float(psi),
                "before_torso_reprojection_px": _camera_residual_record(camera_errors[frame], cameras),
                "trial_torso_reprojection_px": None,
            }
            for frame, psi in enumerate(before, start)
        ]
        report: dict[str, Any] = {
            "start_frame": start,
            "end_frame": stop,
            "body_segment": int(segments[start]),
            "source_context": list(window.source_context),
            "source_path_deg": window.source_path_deg,
            "frames": frames,
        }
        reports.append(report)
        reason = window.exclusion_reason
        if reason is not None:
            report.update(status="guard_excluded", reason=reason)
            continue

        parameters, solver = fit_flip_window(
            start, stop, canonical, skeleton.positions[player], weights,
            previous, placement.position, placement.root_valid & (segments == segments[start]),
            scale=scale, fps=fps, config=config,
        )
        report["solver"] = solver
        if parameters is None:
            report["status"] = "nonconverged"
            continue
        values = parameters.reshape(-1, 4)
        placed = place_canonical_body(
            CanonicalBody(
                canonical.vertices[span], canonical.joints[span],
                canonical.root_from_hip[span], canonical.rotation[span],
            ),
            values[:, 1:], values[:, 0], scale,
        )
        selected: NDArray[np.int64] = np.arange(start, stop, dtype=np.int64)
        raw_error, per_view = _torso_reprojection_errors(
            placed.joints_court, selected, skeleton, grouped, cameras, player
        )
        target = np.zeros_like(mesh_valid)
        target[span] = True
        position, yaw = placement.position.copy(), placement.yaw.copy()
        heading_valid, orient = placement.heading_valid.copy(), placement.global_orient.copy()
        error, view_errors = placement.error.copy(), camera_errors.copy()
        position[span], yaw[span] = placed.position, placed.yaw
        heading_valid[span], orient[span] = placed.heading_valid, placed.global_orient
        error[span], view_errors[span] = raw_error, per_view
        speed_valid = _root_speed_gate(
            position, placement.root_valid, placement.root_reasons, len(cameras), fps
        ).valid[span]
        revised_gate: dict[str, Any] = {}
        effective = _mesh_reprojection_errors(
            replace(
                placement, yaw=yaw, global_orient=orient, heading_valid=heading_valid,
                camera_errors=view_errors, error=error, player_diagnostics=revised_gate,
            ),
            cameras, reprojection_px, config,
            anchor_mesh=original_anchors & ~target, target_rows=target,
        )[span]
        accepted = placed.heading_valid & speed_valid & (effective <= reprojection_px)
        angles = np.rad2deg(principal_yaw(values[:, 0]))
        for index, row in enumerate(frames):
            frame = str(start + index)
            row.update(
                psi_trial_deg=float(angles[index]),
                trial_torso_reprojection_px=_camera_residual_record(per_view[index], cameras),
                trial_effective_px=float(effective[index]) if np.isfinite(effective[index]) else None,
                trial_root_speed_valid=bool(speed_valid[index]),
                trial_heading_valid=bool(placed.heading_valid[index]),
                trial_excluded_camera=revised_gate.get("mesh_reprojection_excluded_camera", {}).get(frame),
                trial_heading_rejection=revised_gate.get("mesh_reprojection_heading_rejections", {}).get(frame),
                trial_passed=bool(accepted[index]),
            )
        if accepted.all():
            updates.append(
                _FlipRefit(span, placed, values[:, 1:], values[:, 0], effective, report)
            )
        else:
            report.update(status="gate_rejected", reason="trial_row_rejected")

    if not updates:
        return []
    # Adjacent proposals in different saved segments can pass alone and violate
    # the speed gate together. In that case both intervals retain the original fit.
    combined = placement.position.copy()
    for update in updates:
        combined[update.span] = update.placed.position
    speed_valid = _root_speed_gate(
        combined, placement.root_valid, placement.root_reasons, len(cameras), fps
    ).valid
    approved = []
    for update in updates:
        report = update.diagnostics
        if not speed_valid[update.span].all():
            report.update(status="gate_rejected", reason="combined_adjacent_speed")
            continue
        report["status"] = "replaced"
        for row in report["frames"]:
            row["psi_after_deg"] = row["psi_trial_deg"]
        approved.append(update)
    return approved


def _place_player(
    recovered_person: RecoveredBody,
    skeleton: triangulation.PlayerSkeleton,
    grouped: GroupedObservations,
    cameras: tuple[PinholeCamera, ...],
    *,
    player: int,
    body: BodyGeometryModel,
    fps: float,
    reprojection_px: float,
    placement_config: TemporalPlacementConfig,
) -> tuple[_PlayerPlacement, NDArray[np.bool_], NDArray[np.float32]]:
    """Apply the mesh gate and commit accepted refits to both transform forms."""
    placement = _fit_player(
        recovered_person, skeleton, grouped, cameras,
        player=player, body=body, fps=fps, placement_config=placement_config,
    )
    diagnostics = placement.player_diagnostics
    if diagnostics is None:
        return placement, np.zeros_like(placement.root_valid), np.zeros_like(placement.yaw)

    error = _mesh_reprojection_errors(placement, cameras, reprojection_px, placement_config)
    mesh_error = np.where(
        np.isfinite(error), error, np.finfo(np.float32).max
    ).astype(np.float32)
    heading_valid = placement.heading_valid & placement.root_valid
    mesh_valid = heading_valid & (error <= reprojection_px)
    torso_observed = skeleton.inliers[player][..., _TORSO_JOINTS].any((0, 2))
    unobserved = np.flatnonzero(placement.root_valid & ~torso_observed)
    if unobserved.size:
        diagnostics["mesh_torso_unobserved_frames"] = unobserved.tolist()
    for held in diagnostics.get("gvhmr_boundary_holds", ()):
        frame = held["frame"]
        held.update(
            root_reason=int(placement.root_reasons[frame]),
            heading_valid=bool(heading_valid[frame]),
            mesh_valid=bool(mesh_valid[frame]),
        )
    for interval in diagnostics["intervals"]:
        if "start_frame" not in interval:
            continue
        frames_slice = slice(interval["start_frame"], interval["end_frame"])
        roots = int(placement.root_valid[frames_slice].sum())
        speed_rejected = int(np.count_nonzero(
            placement.root_reasons[frames_slice] == PointRejection.EXCESSIVE_SPEED
        ))
        interval["validity"] = {
            "solver_valid_frames": roots + speed_rejected,
            "root_valid_frames": roots,
            "heading_valid_frames": int(heading_valid[frames_slice].sum()),
            "mesh_valid_frames": int(mesh_valid[frames_slice].sum()),
            "speed_rejected_frames": speed_rejected,
        }
    if placement_config.gvhmr_flip_refit_seed_deg is not None:
        updates = _post_gate_flip_refits(
            placement, mesh_valid, skeleton, grouped, cameras,
            player, fps, reprojection_px, placement_config,
        )
        for update in updates:
            span, placed = update.span, update.placed
            placement.position[span] = placed.position
            placement.yaw[span] = placed.yaw
            placement.global_orient[span] = placed.global_orient
            mesh_error[span] = update.error
            assert placement.vertices is not None
            placement.vertices[span] = placed.vertices_local
            # The trace packs the saved segments and omits gaps on the native axis.
            start = np.searchsorted(placement.frames, span.start)
            stop = np.searchsorted(placement.frames, span.stop)
            placement.hip_position[start:stop] = update.hip_position
            placement.yaw_correction[start:stop] = update.yaw_correction
    return replace(placement, heading_valid=heading_valid), mesh_valid, mesh_error


def reconstruct_player_bodies(
    grouped: GroupedObservations,
    raw: ObjectObservations,
    skeleton: triangulation.PlayerSkeleton,
    cameras: tuple[PinholeCamera, ...],
    recovered: GVHMROutput,
    *,
    body: BodyGeometryModel | None,
    reprojection_px: float,
    placement_config: TemporalPlacementConfig,
    trace_sink: Callable[[int, PlacementTrace], None] | None = None,
) -> ReconstructedPlayers:
    """Place all bodies, optionally sending snapshots with any accepted refits."""
    players, _, frames = grouped.raw_indices.shape
    position = np.zeros((players, frames, 3), np.float32)
    yaw = np.zeros((players, frames), np.float32)
    root_valid = np.zeros((players, frames), bool)
    heading_valid = root_valid.copy()
    mesh_valid = root_valid.copy()
    poses = np.zeros((players, frames, 63), np.float32)
    orient = np.zeros((players, frames, 3), np.float32)
    betas = np.zeros((players, 10), np.float32)
    roots_reason = np.ones((players, frames), np.uint8)
    mesh_error = np.zeros((players, frames), np.float32)
    vertices: NDArray[np.float32] | None = None
    settings = placement_config.recorded_settings()
    if not placement_config.exclude_single_outlier_view:
        settings.pop("exclude_single_outlier_view")
    if (
        not placement_config.exclude_single_outlier_view
        or placement_config.outlier_view_heading_window_frames is None
    ):
        settings.pop("outlier_view_heading_window_frames")
        settings.pop("outlier_view_heading_max_deg")
    if not placement_config.gvhmr_boundary_hold:
        settings.pop("gvhmr_boundary_hold")
    diagnostics: dict[str, Any] = {
        "source_cameras": {},
        "segments": [],
        "players": {},
        "placement": "coco17_temporal_position_yaw_v1",
        "config": settings,
        "rejection_codes": {reason.name: int(reason) for reason in PlacementRejection},
        "raw_parameters": [],
    }
    if body is not None and players:
        if raw.boxes_xys is None:
            raise ValueError("Body recovery requires recorded detector boxes")
        for player, identity in enumerate(grouped.identities):
            matches = [
                item for item in recovered.bodies if item.person_id == int(identity)
            ]
            if not matches:
                continue
            if len(matches) != 1:
                raise ValueError("Body artifacts contain duplicate person IDs")
            placement, accepted, error = _place_player(
                matches[0],
                skeleton,
                grouped,
                cameras,
                player=player,
                body=body,
                fps=raw.fps,
                reprojection_px=reprojection_px,
                placement_config=placement_config,
            )
            if trace_sink is not None:
                trace_sink(player, _readonly_trace_snapshot(placement))
            diagnostics["source_cameras"][str(int(identity))] = placement.source_camera
            diagnostics["segments"].extend(placement.segment_diagnostics)
            if placement.player_diagnostics is None:
                continue
            diagnostics["players"][str(int(identity))] = placement.player_diagnostics
            betas[player] = placement.betas
            poses[player] = placement.poses
            position[player] = placement.position
            yaw[player] = placement.yaw
            root_valid[player] = placement.root_valid
            roots_reason[player] = placement.root_reasons
            heading_valid[player] = placement.heading_valid
            mesh_error[player] = error
            mesh_valid[player] = accepted
            orient[player, accepted] = placement.global_orient[accepted]
            if placement.vertices is not None:
                if vertices is None:
                    vertices = np.zeros(
                        (
                            players,
                            frames,
                            placement.vertices.shape[1],
                            3,
                        ),
                        np.float32,
                    )
                vertices[player, accepted] = placement.vertices[accepted]
            yaw[player, ~heading_valid[player]] = 0
            poses[player, ~mesh_valid[player]] = 0
            del placement
    return ReconstructedPlayers(
        position,
        yaw,
        root_valid,
        heading_valid,
        mesh_valid,
        poses,
        orient,
        betas,
        vertices,
        roots_reason,
        mesh_error,
        diagnostics,
    )


def placement_weights(
    skeleton: triangulation.PlayerSkeleton,
    grouped: GroupedObservations,
    player: int,
    config: TemporalPlacementConfig,
) -> NDArray[np.float64]:
    """Use triangulation inliers, confidence and reprojection; absent values stay absent."""
    used = skeleton.inliers[player]
    count = used.sum(0)
    rms = np.sqrt(
        np.sum(
            np.where(used, skeleton.reprojection_px[player].astype(np.float64) ** 2, 0),
            axis=0,
        )
        / np.maximum(count, 1)
    )
    confidence = np.sum(
        np.where(used, grouped.confidence[player], 0), axis=0
    ) / np.maximum(count, 1)
    height = skeleton.positions[player, :, :, 2]
    valid = (
        skeleton.valid[player]
        & (count >= 2)
        & (rms <= config.max_reprojection_rms_px)
        & (height >= -0.25)
        & (height < 3.5)
    )
    weights = np.where(
        valid, confidence / (1 + (rms / config.reprojection_weight_sigma_px) ** 2), 0
    )
    weights[:, :5] *= 0.5
    return np.asarray(weights, np.float64)
