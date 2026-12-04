"""Placement traces and scene bodies obey independent metric and mask contracts."""

from __future__ import annotations

import json
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, fields, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.tennis_scene.evaluation.body_placement.heading import (
    HeadingReason,
    player_frame_keys,
)
from src.tennis_scene.evaluation.body_placement.metrics import input_support
from src.tennis_scene.evaluation.body_placement.replay import PlacementClip
from src.tennis_scene.evaluation.body_placement.stages import StageRecorder
from src.tennis_scene.motion_alignment.temporal import (
    PlacementRejection,
    TemporalPlacementConfig,
    fit_supported_track,
)
from src.tennis_scene.multiview_scene.inputs import PlayerInputs
from src.tennis_scene.pipeline.components.body import reconstruction
from src.tennis_scene.pipeline.components.body.body_placement import BodyPlacementOutput
from src.tennis_scene.pipeline.components.body.gvhmr import (
    GVHMROutput,
    RecoveredBody,
    RecoveredBodySegment,
)
from src.tennis_scene.pipeline.components.body.reconstruction import (
    PlacementTrace,
    ReconstructedPlayers,
    reconstruct_player_bodies,
    trace_player_placement,
)
from src.tennis_scene.pipeline.components.body.types import BodyGeometry, BodyParameters
from src.tennis_scene.pipeline.components.people.triangulation import PlayerSkeleton
from src.tennis_scene.pipeline.observation_types import (
    GroupedObservations,
    ObjectObservations,
)
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.utils.geometry.triangulation import PinholeCamera

FRAMES = 16
VERTICES = 4
IDENTITY = 7
REPROJECTION_PX = 20.0
# The hip midpoint is (0, 0, 1), distinct from vertex 0 / SMPL joint0.
JOINTS = np.array(
    [
        [0.0, 0.0, 1.75],
        [-0.0625, 0.125, 1.75],
        [0.0625, 0.125, 1.75],
        [-0.125, 0.0625, 1.75],
        [0.125, 0.0625, 1.75],
        [-0.25, 0.0, 1.5],
        [0.25, 0.0, 1.5],
        [-0.375, 0.125, 1.25],
        [0.375, 0.125, 1.25],
        [-0.5, 0.25, 1.0],
        [0.5, 0.25, 1.0],
        [-0.125, 0.0, 1.0],
        [0.125, 0.0, 1.0],
        [-0.125, 0.0, 0.5],
        [0.125, 0.0, 0.5],
        [-0.125, 0.0, 0.125],
        [0.125, 0.0, 0.125],
    ],
    np.float32,
)
VERTEX_POINTS = np.array(
    [[0.25, -0.125, 1.125], [0.5, 0, 1.5], [-0.25, 0.375, 0.75], [0.125, -0.25, 1.75]],
    np.float32,
)


class _FakeGeometry:
    """Tiny articulated mesh; only the external SMPL reconstructor is replaced."""

    def __init__(self) -> None:
        self.unloaded = False
        self.calls: list[BodyParameters] = []

    def load(self) -> None:
        pass

    @property
    def root_regressor(self) -> NDArray[np.float64]:
        return np.array([1.0, 0.0, 0.0, 0.0])

    def reconstruct(self, parameters: BodyParameters) -> BodyGeometry:
        self.calls.append(parameters)
        vertices = np.broadcast_to(
            VERTEX_POINTS, (len(parameters.body_pose), VERTICES, 3)
        ).copy()
        vertices[:, 3, 0] += parameters.body_pose[:, 0]
        rotation = Rotation.from_rotvec(parameters.global_orient).as_matrix()
        vertices = (
            np.einsum("tij,tvj->tvi", rotation, vertices) + parameters.transl[:, None]
        )
        joints = np.einsum("tij,kj->tki", rotation, JOINTS) + parameters.transl[:, None]
        return BodyGeometry(vertices.astype(np.float32), joints.astype(np.float32))

    def unload(self) -> None:
        self.unloaded = True


@dataclass(frozen=True)
class _Case:
    skeleton: PlayerSkeleton
    grouped: GroupedObservations
    raw: ObjectObservations
    cameras: tuple[PinholeCamera, ...]
    recovered: GVHMROutput
    geometry: _FakeGeometry
    config: TemporalPlacementConfig


def _build_case(*, camera_quarter_turn: bool = False, four_views: bool = False) -> _Case:
    intrinsic = np.array([[800.0, 0, 640.0], [0, 800.0, 360.0], [0, 0, 1.0]])
    first_rotation = (
        np.array([[0.0, -1, 0], [1.0, 0, 0], [0, 0, 1]])
        if camera_quarter_turn
        else np.eye(3)
    )
    cameras: tuple[PinholeCamera, ...] = (
        PinholeCamera("cam0", intrinsic, first_rotation, np.array([0.0, 0, 8])),
        PinholeCamera(
            "cam1",
            intrinsic,
            Rotation.from_euler("y", 0.4).as_matrix(),
            np.array([0.5, 0, 8.0]),
        ),
    )
    if four_views:
        cameras += (
            PinholeCamera("cam2", intrinsic, np.eye(3), np.array([-0.75, 0.5, 7.0])),
            PinholeCamera("cam3", intrinsic, np.eye(3), np.array([0.25, -1.0, 9.0])),
        )
    views = len(cameras)
    segments = []
    for source, beta in (
        (np.array([0, 5], np.int64), 0.25),
        (np.array([8, 11, 13], np.int64), 0.75),
    ):
        pose: NDArray[np.float32] = np.zeros((len(source), 63), np.float32)
        pose[:, 0] = 0.02 * source
        orient: NDArray[np.float32] = np.zeros((len(source), 3), np.float32)
        orient[:, 2] = np.pi / 2 if camera_quarter_turn else 0
        betas: NDArray[np.float32] = np.zeros((len(source), 10), np.float32)
        betas[:, 0] = beta
        # Camera-space translation cancels; it must not enter court placement.
        transl = np.column_stack(
            (2 + 0.1 * source, np.full(len(source), -0.5), np.full(len(source), 3))
        ).astype(np.float32)
        segments.append(
            RecoveredBodySegment(
                source, BodyParameters(pose, orient, betas, transl), len(source)
            )
        )

    valid: NDArray[np.bool_] = np.zeros((FRAMES, 17), bool)
    valid[:6] = True
    valid[8:14] = True
    valid[[3, 10], 3:] = False
    # A hand-specified known solution: scale 5/4, yaw +90 degrees,
    # hip (3/2, -2, 5/4). No production placement helper generates targets.
    target: NDArray[np.float32] = np.zeros((FRAMES, 17, 3), np.float32)
    target[:6, :, 0] = 1.5 - 1.25 * JOINTS[:, 1]
    target[:6, :, 1] = -2 + 1.25 * JOINTS[:, 0]
    target[:6, :, 2] = 1.25 + 1.25 * (JOINTS[:, 2] - 1)
    target[8:14] = [2, -0.5, 1]  # Collapsed bones cannot determine yaw.
    target[~valid] = 0
    uv: NDArray[np.float32] = np.zeros((1, views, FRAMES, 17, 2), np.float32)
    for view, camera in enumerate(cameras):
        projected, front = camera.project(target.astype(np.float64))
        assert front[valid].all()
        uv[0, view, valid] = projected[valid]
    inliers = np.broadcast_to(valid[None, None], (1, views, FRAMES, 17)).copy()
    confidence = np.where(
        inliers, np.array([0.8] + [1.0] * (views - 1))[None, :, None, None], 0
    ).astype(np.float32)
    skeleton = PlayerSkeleton(
        target[None].copy(),
        valid[None].copy(),
        np.zeros((1, FRAMES, 17), np.uint8),
        inliers,
        np.where(inliers, 2, 0).astype(np.float32),
    )
    grouped = GroupedObservations(
        np.array([IDENTITY], np.int64),
        uv,
        confidence,
        inliers.copy(),
        np.zeros((1, views, FRAMES), np.int64),
    )
    raw = ObjectObservations(
        tuple(camera.camera_id for camera in cameras),
        (1280, 720),
        30.0,
        np.zeros((views, FRAMES, 1, 17, 2), np.float32),
        np.zeros((views, FRAMES, 1, 17), np.float32),
        np.ones((views, FRAMES, 1), bool),
        np.zeros((views, 1), np.int64),
        np.zeros((views, FRAMES, 1, 3), np.float32),
    )
    return _Case(
        skeleton,
        grouped,
        raw,
        cameras,
        GVHMROutput((RecoveredBody(IDENTITY, "cam0", tuple(segments)),)),
        _FakeGeometry(),
        TemporalPlacementConfig(),
    )


def _reconstruct(
    case: _Case,
    trace_sink: Callable[[int, PlacementTrace], None] | None = None,
    *,
    reprojection_px: float = REPROJECTION_PX,
) -> ReconstructedPlayers:
    return reconstruct_player_bodies(
        case.grouped,
        case.raw,
        case.skeleton,
        case.cameras,
        case.recovered,
        body=case.geometry,
        reprojection_px=reprojection_px,
        placement_config=case.config,
        trace_sink=trace_sink,
    )


def _trace(case: _Case) -> PlacementTrace:
    return trace_player_placement(
        case.recovered.bodies[0],
        case.skeleton,
        case.grouped,
        case.cameras,
        player=0,
        body=case.geometry,
        fps=case.raw.fps,
        reprojection_px=REPROJECTION_PX,
        placement_config=case.config,
    )


def test_trace_fields_shapes_and_segment_cameras() -> None:
    trace = _trace(_build_case())
    frames = np.r_[np.arange(6), np.arange(8, 14)]
    assert trace.identity == IDENTITY
    np.testing.assert_array_equal(trace.frames, frames)
    np.testing.assert_array_equal(trace.segment_ids, [0] * 6 + [1] * 6)
    assert trace.segment_camera_ids == ("cam0", "cam0")
    for value, shape, dtype in (
        (trace.frames, (12,), np.int64),
        (trace.segment_ids, (12,), np.int64),
        (trace.vertices_local, (12, VERTICES, 3), np.float32),
        (trace.joints_local, (12, 17, 3), np.float64),
        (trace.target_joints, (12, 17, 3), np.float32),
        (trace.target_weights, (12, 17), np.float64),
        (trace.hip_position, (12, 3), np.float64),
        (trace.yaw_correction, (12,), np.float64),
        (trace.valid, (12,), np.bool_),
        (trace.reasons, (12,), np.uint8),
    ):
        assert value.shape == shape
        assert value.dtype == dtype


@pytest.mark.parametrize(
    "camera_quarter_turn", [False, True], ids=["identity-camera", "rotated-camera"]
)
def test_trace_recovers_known_transform(camera_quarter_turn: bool) -> None:
    case = _build_case(camera_quarter_turn=camera_quarter_turn)
    trace = _trace(case)
    assert trace.scale == pytest.approx(1.25, abs=1e-6)
    for index, frame in enumerate(trace.frames):
        if frame in (3, 10):
            np.testing.assert_array_equal(trace.vertices_local[index], 0)
            np.testing.assert_array_equal(trace.joints_local[index], 0)
            continue
        expected_u = np.array(
            [
                [0.25, -0.125, 0.125],
                [0.5, 0, 0.5],
                [-0.25, 0.375, -0.25],
                [0.125 + 0.02 * frame, -0.25, 0.75],
            ]
        )
        np.testing.assert_allclose(trace.vertices_local[index], expected_u, atol=1e-6)
        np.testing.assert_allclose(
            trace.joints_local[index], JOINTS - [0, 0, 1], atol=1e-6
        )
        if not trace.valid[index]:
            continue
        np.testing.assert_allclose(
            trace.hip_position[index], [1.5, -2, 1.25], atol=1e-6
        )
        assert trace.yaw_correction[index] == pytest.approx(np.pi / 2, abs=1e-6)
        world = (
            trace.hip_position[index]
            + trace.scale
            * (
                Rotation.from_euler("z", trace.yaw_correction[index]).as_matrix()
                @ trace.vertices_local[index].T
            ).T
        )
        expected_world = np.array(
            [
                [1.65625, -1.6875, 1.40625],
                [1.5, -1.375, 1.875],
                [1.03125, -2.3125, 0.9375],
                [1.8125, -1.84375 + 0.025 * frame, 2.1875],
            ]
        )
        np.testing.assert_allclose(world, expected_world, atol=2e-6)


def test_reconstruction_preserves_known_body_and_renderer_transform() -> None:
    case = _build_case()
    traces: dict[int, PlacementTrace] = {}
    players = _reconstruct(case, trace_sink=traces.__setitem__)
    assert list(traces) == [0]
    trace = traces[0]
    expected_valid: NDArray[np.bool_] = np.zeros(FRAMES, bool)
    expected_valid[[0, 1, 2, 4, 5]] = True
    for mask in (
        players.root_valid[0],
        players.heading_valid[0],
        players.smpl_valid[0],
    ):
        np.testing.assert_array_equal(mask, expected_valid)
    np.testing.assert_array_equal(trace.valid, expected_valid[trace.frames])
    np.testing.assert_array_equal(players.root_reasons[0, trace.frames], trace.reasons)
    # (2 * 1/4 + 3 * 3/4) / 5 = 11/20, shared by both segments.
    np.testing.assert_allclose(players.betas[0], [0.55] + [0] * 9, atol=1e-7)
    for parameters in case.geometry.calls:
        np.testing.assert_allclose(
            parameters.betas,
            np.tile([0.55] + [0] * 9, (len(parameters.betas), 1)),
            atol=1e-7,
        )
    assert players.vertices_local is not None
    for frame in np.flatnonzero(expected_valid):
        np.testing.assert_allclose(
            players.position[0, frame], [1.65625, -1.6875, 1.40625], atol=1e-6
        )
        assert players.yaw[0, frame] == pytest.approx(np.pi / 2, abs=1e-6)
        np.testing.assert_allclose(
            players.global_orient[0, frame], [np.pi / 2, 0, 0], atol=1e-6
        )
        expected_pose: NDArray[np.float32] = np.zeros(63)
        expected_pose[0] = 0.02 * frame
        np.testing.assert_allclose(
            players.body_pose[0, frame], expected_pose, atol=1e-7
        )
        expected_vertices = 1.25 * np.array(
            [
                [0, 0, 0],
                [0.25, 0.125, 0.375],
                [-0.5, 0.5, -0.375],
                [-0.125 + 0.02 * frame, -0.125, 0.625],
            ]
        )
        np.testing.assert_allclose(
            players.vertices_local[0, frame], expected_vertices, atol=1e-6
        )
        # The renderer consumes position/yaw/global_orient/vertices_local.
        y_up_to_z_up = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
        rotation = (
            Rotation.from_euler("z", players.yaw[0, frame]).as_matrix()
            @ y_up_to_z_up
            @ Rotation.from_rotvec(players.global_orient[0, frame]).as_matrix().T
        )
        world = (
            players.vertices_local[0, frame] @ rotation.T + players.position[0, frame]
        )
        expected_world = np.array(
            [
                [1.65625, -1.6875, 1.40625],
                [1.5, -1.375, 1.875],
                [1.03125, -2.3125, 0.9375],
                [1.8125, -1.84375 + 0.025 * frame, 2.1875],
            ]
        )
        np.testing.assert_allclose(world, expected_world, atol=2e-6)
    for value in (
        players.position[0],
        players.yaw[0],
        players.body_pose[0],
        players.global_orient[0],
        players.vertices_local[0],
    ):
        np.testing.assert_array_equal(value[~expected_valid], 0)
    np.testing.assert_allclose(players.mesh_reprojection_px[0], 0, atol=1e-3)
    assert players.diagnostics["players"][str(IDENTITY)]["scale"] == trace.scale
    assert players.diagnostics["source_cameras"][str(IDENTITY)] == "cam0"
    assert not case.geometry.unloaded  # The caller owns the borrowed geometry.
    case.geometry.unload()


def test_reprojection_gate_preserves_roots_and_ignores_non_torso_outliers() -> None:
    case = _build_case()
    case.grouped.uv_px[0, 1, 1, 6] += [21.0, 0]
    case.grouped.uv_px[0, 0, 2, 0] += [100.0, 0]  # Face is not a torso gate.
    case.skeleton.inliers[0, 0, 4, 6] = False
    case.grouped.uv_px[0, 0, 4, 6] += [100.0, 0]  # A rejected view is not evidence.
    trace = _trace(case)
    players = _reconstruct(case)
    np.testing.assert_array_equal(players.root_valid[0, trace.frames], trace.valid)
    np.testing.assert_array_equal(players.heading_valid, players.root_valid)
    assert players.root_valid[0, 1] and not players.smpl_valid[0, 1]
    assert players.smpl_valid[0, [0, 2, 4, 5]].all()
    assert players.mesh_reprojection_px[0, 1] == pytest.approx(21.0, abs=1e-3)
    np.testing.assert_allclose(
        players.mesh_reprojection_px[0, [0, 2, 4, 5]], 0, atol=1e-3
    )
    assert players.vertices_local is not None
    for value in (
        players.body_pose[0, 1],
        players.global_orient[0, 1],
        players.vertices_local[0, 1],
    ):
        np.testing.assert_array_equal(value, 0)


def test_mesh_gate_can_exclude_one_outlier_with_two_supporting_views() -> None:
    case = _build_case(four_views=True)
    pixels = case.grouped.uv_px
    pixels[0, :, 0, 6, 0] += [9, 17, 31, 63]
    pixels[0, :, 1, 6, 0] += [41, 61, 15, 20]
    pixels[0, :, 2, 6, 0] += [55, 16, 0, 0]
    case.skeleton.inliers[0, 2:, 2, [5, 6, 11, 12]] = False
    pixels[0, :, 4, 6, 0] += [47, 23, 12, 99]
    case.skeleton.inliers[0, 3, 4, [5, 6, 11, 12]] = False
    pixels[0, 2, 5, 6, 0] += 39.5
    pixels[0, 2, 5, 0, 0] += 90  # A face outlier cannot change the gate.
    base = _reconstruct(case, reprojection_px=40)
    candidate = _reconstruct(
        replace(case, config=replace(case.config, exclude_single_outlier_view=True)),
        reprojection_px=40,
    )
    np.testing.assert_array_equal(np.flatnonzero(base.smpl_valid[0]), [5])
    np.testing.assert_array_equal(np.flatnonzero(candidate.smpl_valid[0]), [0, 4, 5])
    np.testing.assert_allclose(
        base.mesh_reprojection_px[0, :6], [63, 61, 55, 0, 47, 39.5], atol=1e-3
    )
    np.testing.assert_allclose(
        candidate.mesh_reprojection_px[0, :6], [31, 61, 55, 0, 23, 39.5], atol=1e-3
    )
    for field in ("position", "yaw", "root_valid", "heading_valid", "root_reasons"):
        np.testing.assert_array_equal(getattr(candidate, field), getattr(base, field))
    key = "mesh_reprojection_excluded_camera"
    assert key not in base.diagnostics["players"][str(IDENTITY)]
    assert "exclude_single_outlier_view" not in base.diagnostics["config"]
    assert candidate.diagnostics["players"][str(IDENTITY)][key] == {
        "0": "cam3",
        "4": "cam0",
    }


@pytest.mark.parametrize("status", ["replaced", "gate_rejected", "nonconverged"])
def test_post_gate_flip_refit_commits_only_complete_intervals(
    status: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _build_case(four_views=True)
    baseline = _reconstruct(case, reprojection_px=10)
    config = replace(
        case.config, gvhmr_flip_refit_seed_deg=90, gvhmr_flip_refit_grow_deg=60,
        gvhmr_flip_refit_max_deg=45, gvhmr_flip_refit_sigma_deg=10,
    )
    trace = reconstruction._fit_player(
        case.recovered.bodies[0], case.skeleton, case.grouped, case.cameras,
        player=0, body=case.geometry, fps=case.raw.fps, placement_config=config,
    )
    assert trace.canonical is not None
    assert trace.canonical.rotation.shape == (FRAMES, 3, 3)
    assert baseline.smpl_valid[0, 1:3].all()
    flat_source_heading = Rotation.from_euler("x", np.pi / 2).as_matrix()
    synthetic_yaw = np.zeros_like(trace.yaw_correction)
    synthetic_yaw[1:3] = np.deg2rad([110, 95])

    def primary_placement(*_args: Any, **_kwargs: Any) -> PlacementTrace:
        assert trace.canonical is not None
        return replace(
            trace, yaw_correction=synthetic_yaw,
            player_diagnostics=deepcopy(trace.player_diagnostics),
            canonical=replace(
                trace.canonical,
                rotation=np.broadcast_to(flat_source_heading, trace.canonical.rotation.shape),
            ),
        )

    calls = []

    def local_parameters(start: int, stop: int, *_args: Any, **_kwargs: Any):
        calls.append((start, stop))
        diagnostics = {"success": status != "nonconverged"}
        if status == "nonconverged":
            return None, diagnostics
        yaw = np.deg2rad([95, 130 if status == "gate_rejected" else 95])
        return np.column_stack((yaw, trace.hip_position[1:3])).ravel(), diagnostics

    monkeypatch.setattr(reconstruction, "_fit_player", primary_placement)
    monkeypatch.setattr(reconstruction, "fit_flip_window", local_parameters)
    disabled = _reconstruct(case, reprojection_px=10)
    assert calls == []
    candidate = _reconstruct(replace(case, config=config), reprojection_px=10)
    assert calls == [(1, 3)]
    for field in fields(ReconstructedPlayers):
        name = field.name
        if name == "diagnostics":
            continue
        before, off, after = (getattr(r, name) for r in (baseline, disabled, candidate))
        assert before.tobytes() == off.tobytes(), name
        if status != "replaced" or name == "betas":
            assert before.tobytes() == after.tobytes(), name
        else:
            untouched = [0, *range(3, FRAMES)]
            assert before[:, untouched].tobytes() == after[:, untouched].tobytes(), name

    assert "gvhmr_flip_refits" not in disabled.diagnostics["players"][str(IDENTITY)]
    report, = candidate.diagnostics["players"][str(IDENTITY)]["gvhmr_flip_refits"]
    assert report["status"] == status
    rows = report["frames"]
    assert [r["frame"] for r in rows] == [1, 2]
    assert [r["psi_before_deg"] for r in rows] == pytest.approx([110, 95])
    if status == "nonconverged":
        assert all(r["trial_torso_reprojection_px"] is None for r in rows)
    else:
        assert all(set(r["trial_torso_reprojection_px"]) == {"cam0", "cam1", "cam2", "cam3"} for r in rows)
        assert all(r["trial_root_speed_valid"] for r in rows)
        assert rows[0]["trial_effective_px"] < 10
        assert [r["trial_passed"] for r in rows] == [True, status == "replaced"]
    if status == "replaced":
        np.testing.assert_allclose(candidate.yaw[0, 1:3], np.deg2rad([95, 95]), atol=1e-6)
        assert [r["psi_after_deg"] for r in rows] == pytest.approx([95, 95])
    else:
        assert [r["psi_after_deg"] for r in rows] == pytest.approx([110, 95])


def test_mesh_gate_checks_physical_heading_against_original_mesh_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _build_case(four_views=True)
    trace = _trace(case)
    assert isinstance(trace, reconstruction._PlayerPlacement)

    # Inject a fitted trajectory to control the gate inputs independently of
    # the solver. A zero compensation makes SMPL front point 90° below yaw.
    yaw: NDArray[np.float32] = np.zeros(FRAMES, np.float32)
    yaw[:11] = np.deg2rad([264, 260, 267, 275, -80, -38, -80, -40, -40, -80, -40])
    yaw[12:14] = yaw[10]
    compensation: NDArray[np.float32] = np.zeros((FRAMES, 3), np.float32)
    compensation[3, 0] = np.pi  # Reverse the front without changing the left axis.
    compensation[[6, 9], 0] = np.pi / 2  # Physical front is vertical.
    has_fit: NDArray[np.bool_] = np.zeros(FRAMES, bool)
    has_fit[:11] = has_fit[12:14] = True
    camera_errors = np.full((FRAMES, 4), -np.inf)
    camera_errors[has_fit] = [10, 8, 9, 60]
    camera_errors[[1, 4, 9, 12, 13], 3] = 7
    original_error = np.maximum(camera_errors.max(-1), 0)
    after_speed = has_fit.copy()
    after_speed[12:14] = False  # Both ends of an excessive-speed edge.

    def synthetic_trace(
        *_args: Any, placement_config: TemporalPlacementConfig, **_kwargs: Any
    ) -> PlacementTrace:
        return replace(
            trace,
            frames=np.arange(FRAMES, dtype=np.int64),
            valid=after_speed,
            root_valid=after_speed,
            heading_valid=has_fit,
            yaw=yaw,
            global_orient=compensation,
            error=original_error,
            camera_errors=(
                camera_errors if placement_config.exclude_single_outlier_view else None
            ),
            player_diagnostics={"intervals": []},
        )

    monkeypatch.setattr(reconstruction, "_fit_player", synthetic_trace)
    base = _reconstruct(case, reprojection_px=40)
    heading_config = replace(
        case.config,
        outlier_view_heading_window_frames=3,
        outlier_view_heading_max_deg=45,
    )
    disabled = _reconstruct(replace(case, config=heading_config), reprojection_px=40)
    candidate = _reconstruct(
        replace(
            case, config=replace(heading_config, exclude_single_outlier_view=True)
        ),
        reprojection_px=40,
    )
    np.testing.assert_array_equal(np.flatnonzero(base.smpl_valid[0]), [1, 4, 9])
    np.testing.assert_array_equal(
        np.flatnonzero(candidate.smpl_valid[0]), [0, 1, 2, 4, 5, 7, 9]
    )
    for field in fields(ReconstructedPlayers):
        if field.name == "diagnostics":
            assert disabled.diagnostics == base.diagnostics
        else:
            np.testing.assert_array_equal(
                getattr(disabled, field.name), getattr(base, field.name)
            )
    for name in ("position", "yaw", "root_valid", "heading_valid", "root_reasons"):
        np.testing.assert_array_equal(getattr(candidate, name), getattr(base, name))
    np.testing.assert_array_equal(
        candidate.mesh_reprojection_px[0, :11],
        [10, 10, 10, 60, 10, 10, 60, 10, 60, 10, 60],
    )
    diagnostics = candidate.diagnostics["players"][str(IDENTITY)]
    assert diagnostics["mesh_reprojection_excluded_camera"] == {
        frame: "cam3" for frame in ("0", "2", "5", "7")
    }
    rejected = diagnostics["mesh_reprojection_heading_rejections"]
    assert set(rejected) == {"3", "6", "8", "10"}
    assert rejected["3"] == {
        "reason": "heading_difference_exceeded",
        # The shortest arc from 170° to -170° is +20°. At two thirds
        # of the way the front is 183 1/3°, versus 5° after flipping.
        "difference_deg": pytest.approx(178 + 1 / 3, abs=1e-4),
        "previous_frame": 1,
        "next_frame": 4,
    }
    assert rejected["6"]["reason"] == "heading_unavailable"
    for frame in ("8", "10"):
        assert rejected[frame] == {
            "reason": "no_original_mesh_heading_in_window",
            "difference_deg": None,
            "previous_frame": None,
            "next_frame": None,
        }


def test_trace_reports_missing_and_rejected_frames() -> None:
    case = _build_case()
    trace = _trace(case)
    expected = [
        0,
        0,
        0,
        PlacementRejection.INSUFFICIENT_JOINTS,
        0,
        0,
        PlacementRejection.UNOBSERVABLE_YAW,
        PlacementRejection.UNOBSERVABLE_YAW,
        PlacementRejection.INSUFFICIENT_JOINTS,
        PlacementRejection.UNOBSERVABLE_YAW,
        PlacementRejection.UNOBSERVABLE_YAW,
        PlacementRejection.UNOBSERVABLE_YAW,
    ]
    np.testing.assert_array_equal(trace.reasons, expected)
    np.testing.assert_array_equal(trace.valid, np.array(expected) == 0)
    np.testing.assert_array_equal(trace.hip_position[~trace.valid], 0)
    np.testing.assert_array_equal(trace.yaw_correction[~trace.valid], 0)
    players = _reconstruct(case)
    np.testing.assert_array_equal(players.root_reasons[0, trace.frames], expected)
    np.testing.assert_array_equal(players.root_reasons[0, [6, 7, 14, 15]], 1)


def _build_boundary_case(*, four_views: bool = False) -> _Case:
    case = _build_case(four_views=four_views)
    segments = []
    for start, last, shape in ((2, 4, 0.2), (6, 8, 0.55), (12, 13, 0.8)):
        source = np.array([start, last], np.int64)
        pose: NDArray[np.float32] = np.zeros((2, 63), np.float32)
        pose[:, 0] = [start * 0.02, last * 0.02]
        betas: NDArray[np.float32] = np.zeros((2, 10), np.float32)
        betas[:, 0] = [shape, shape + 0.01]
        segments.append(RecoveredBodySegment(
            source,
            BodyParameters(pose, np.zeros((2, 3), np.float32), betas,
                           np.array([[3, 1, 2], [4, 2, 3]], np.float32)),
            2,
        ))
    target = case.skeleton.positions[0]
    target[:] = target[0].copy()
    target[:, :, 0] += np.arange(FRAMES, dtype=np.float32)[:, None] * 0.0125
    case.skeleton.valid[:] = True
    case.skeleton.inliers[:] = True
    case.grouped.visibility[:] = True
    case.grouped.confidence[:] = 1.0
    for view, camera in enumerate(case.cameras):
        case.grouped.uv_px[0, view] = camera.project(target)[0]
    case.skeleton.inliers[0, 1:, 9, 4:] = False  # Four joints have multiview weights.
    case.grouped.raw_indices[0, :, 11] = -1  # Stale skeleton cannot authorize a hold.
    return replace(
        case,
        recovered=GVHMROutput((RecoveredBody(IDENTITY, "cam0", tuple(segments)),)),
        config=replace(case.config, gvhmr_boundary_hold="fixed_endpoint"),
    )


def _without_boundary_hold(case: _Case) -> _Case:
    return replace(
        case, geometry=_FakeGeometry(),
        config=replace(case.config, gvhmr_boundary_hold=False),
    )


def test_gvhmr_boundary_hold_requires_unique_edge_and_supported_observations() -> None:
    case = _build_boundary_case()
    baseline_case = _without_boundary_hold(case)
    baseline_trace: list[PlacementTrace] = []
    baseline = _reconstruct(baseline_case, lambda _, trace: baseline_trace.append(trace))
    trace_calls: list[PlacementTrace] = []
    placed = _reconstruct(case, lambda _, trace: trace_calls.append(trace))
    assert "gvhmr_boundary_hold" not in baseline.diagnostics["config"]
    np.testing.assert_array_equal(
        np.flatnonzero(placed.smpl_valid[0] & ~baseline.smpl_valid[0]), [1, 14]
    )
    # Farther, tied, joint-insufficient, and observation-free rows stay outside.
    np.testing.assert_array_equal(placed.root_reasons[0, [0, 5, 9, 10, 11, 15]], 1)
    np.testing.assert_array_equal(trace_calls[0].frames, [2, 3, 4, 6, 7, 8, 12, 13])
    for field in fields(PlacementTrace):
        np.testing.assert_array_equal(
            getattr(trace_calls[0], field.name), getattr(baseline_trace[0], field.name)
        )
    untouched: NDArray[np.bool_] = np.ones(FRAMES, bool)
    untouched[[1, 14]] = False
    for field in fields(ReconstructedPlayers):
        left, right = getattr(baseline, field.name), getattr(placed, field.name)
        if isinstance(left, np.ndarray):
            np.testing.assert_array_equal(
                left if field.name == "betas" else left[:, untouched],
                right if field.name == "betas" else right[:, untouched],
                err_msg=field.name,
            )
    baseline_player = baseline.diagnostics["players"][str(IDENTITY)]
    placed_player = placed.diagnostics["players"][str(IDENTITY)]
    assert placed_player["scale_pairs"] == baseline_player["scale_pairs"]

    # The first reconstruction calls contain the same saved rows; each hold is
    # reconstructed in its own batch using the recorded endpoint shape and pose.
    calls = case.geometry.calls
    assert [len(call.body_pose) for call in calls] == [3, 3, 2, 1, 1]
    np.testing.assert_allclose(placed.body_pose[0, [1, 14], 0], [0.04, 0.26])
    np.testing.assert_allclose(
        [calls[-2].betas[0, 0], calls[-1].betas[0, 0]], [0.2, 0.81],
    )
    np.testing.assert_allclose(placed.yaw[0, [1, 14]], np.pi / 2, atol=1e-5)
    jumps = placed.position[0, [1, 14]] - baseline.position[0, [2, 13]]
    assert -0.0125 < jumps[0, 0] < 0 < jumps[1, 0] < 0.0125
    np.testing.assert_allclose(jumps[:, 1:], 0, atol=1e-5)
    rows = placed_player["gvhmr_boundary_holds"]
    assert [(row["frame"], row["segment_id"], row["source_frame"]) for row in rows] == [
        (1, 0, 2), (14, 2, 13),
    ]
    assert all(row["mesh_valid"] for row in rows)
    assert all(set(row["torso_reprojection_px"]) == {"cam0", "cam1"} for row in rows)


@pytest.mark.parametrize("gate", ("reprojection", "speed"))
def test_gvhmr_boundary_hold_uses_existing_gates(gate: str) -> None:
    case = _build_boundary_case()
    frame = 14
    if gate == "reprojection":
        # The observation coincides with the fitted endpoint before the pixel
        # outlier, so the data and temporal prior favor the same placement.
        target = case.skeleton.positions[0]
        target[frame] = target[frame - 1]
        for view, camera in enumerate(case.cameras):
            case.grouped.uv_px[0, view, frame] = camera.project(target[frame])[0]
        case.grouped.uv_px[0, 1, frame, 6, 0] += REPROJECTION_PX + 1
    else:
        target = case.skeleton.positions[0, frame]
        target[:, 0] += 0.8
        for view, camera in enumerate(case.cameras):
            case.grouped.uv_px[0, view, frame] = camera.project(target)[0]
        case = replace(case, config=replace(case.config, temporal_weight=1e-8))
    recorder = _stage_recorder(case)
    placed = _reconstruct(case, trace_sink=recorder)
    hold = placed.diagnostics["players"][str(IDENTITY)]["gvhmr_boundary_holds"][-1]
    assert hold["frame"] == frame
    assert not hold["mesh_valid"] and not placed.smpl_valid[0, frame]
    if gate == "reprojection":
        assert placed.root_valid[0, frame]
        assert hold["torso_reprojection_px"]["cam1"] == pytest.approx(21.0, abs=1e-3)
        assert placed.smpl_valid[0, frame - 1]
    else:
        baseline = _reconstruct(_without_boundary_hold(case))
        assert hold["root_reason"] == placed.root_reasons[0, frame] == 6
        assert not placed.root_valid[0, frame]
        assert placed.smpl_valid[0, frame - 1]
        np.testing.assert_array_equal(
            placed.position[0, frame - 1], baseline.position[0, frame - 1]
        )
        assert placed.root_reasons[0, frame - 1] == baseline.root_reasons[0, frame - 1] == 0
        assert max(hold["torso_reprojection_px"].values()) < REPROJECTION_PX

    stages = recorder.finish(placed)
    held = (0, [1, frame])
    np.testing.assert_array_equal(stages["body_segment_id"][held], [-1, -1])
    np.testing.assert_array_equal(
        stages["boundary_hold_root_valid"][held], [True, gate == "reprojection"]
    )
    np.testing.assert_array_equal(stages["final_rotation_valid"][held], [True, False])
    assert not stages["fit_valid_before_gates"][held].any()
    assert np.isnan(stages["source_root_body_to_court"][held]).all()
    assert np.isnan(stages["renderer_contract_delta_rad"][held]).all()
    np.testing.assert_allclose(
        stages["final_root_body_to_court"][0, 1],
        Rotation.from_euler("z", np.pi / 2).as_matrix(),
        atol=1e-6,
    )
    assert np.isnan(stages["final_root_body_to_court"][0, frame]).all()
    assert np.isnan(stages["final_heading_rad"][0, frame])
    assert np.isnan(stages["final_step_rad"][0, [1, 2]]).all()
    assert np.isnan(stages["final_angular_acceleration_court_rad_s2"][0, 2]).all()
    assert np.isfinite(stages["final_step_rad"][0, 3])


def test_gvhmr_boundary_hold_requires_a_placed_endpoint() -> None:
    case = _build_boundary_case()
    case.skeleton.valid[0, 13, 4:] = False
    placed = _reconstruct(case)
    hold = placed.diagnostics["players"][str(IDENTITY)]["gvhmr_boundary_holds"][-1]
    assert placed.root_reasons[0, 13] == PlacementRejection.INSUFFICIENT_JOINTS
    assert not placed.root_valid[0, 14] and placed.root_reasons[0, 14] == 1
    assert hold["frame"] == 14 and hold["fit_status"] == "anchor_unavailable"


def test_gvhmr_boundary_hold_regularizes_yaw_against_the_fit() -> None:
    case = _build_boundary_case()
    frame = 14
    endpoint = case.skeleton.positions[0, frame - 1]
    hip = endpoint[11:13].mean(0)
    turn = Rotation.from_euler("z", 30, degrees=True)
    observed = case.skeleton.positions[0, frame]
    observed[:] = turn.apply(endpoint - hip) + hip
    for view, camera in enumerate(case.cameras):
        case.grouped.uv_px[0, view, frame] = camera.project(observed)[0]

    placed = _reconstruct(case)
    assert placed.smpl_valid[0, frame]
    # The baseline fits +90 degrees while the new observations favor +120.
    yaw_step = np.rad2deg(placed.yaw[0, frame] - placed.yaw[0, frame - 1])
    assert 0 < yaw_step < 5


def _build_boundary_outlier_case() -> _Case:
    case = _build_boundary_case(four_views=True)
    case.grouped.raw_indices[0, :, 1] = -1  # Focus on the last saved endpoint.
    # Tilt the source by 30° so its +Z front has a measurable XY projection.
    for segment in case.recovered.bodies[0].segments:
        segment.parameters.global_orient[:, 0] = np.deg2rad(30)
    # The known +90° yaw takes the source tilt axis from X to Y.
    target = case.skeleton.positions[0]
    hips = target[:, 11:13].mean(1, keepdims=True)
    tilt = Rotation.from_euler("y", 30, degrees=True).as_matrix()
    target[:] = (target - hips) @ tilt.T + hips
    hip = hips[13, 0]
    target[14] = Rotation.from_euler("z", 100, degrees=True).apply(target[13] - hip) + hip
    for view, camera in enumerate(case.cameras):
        case.grouped.uv_px[0, view] = camera.project(target)[0]
    case.grouped.uv_px[0, :, 13, 6, 0] += [3, 7, 12, 29]
    return replace(
        case,
        raw=replace(case.raw, fps=15.0),
        config=replace(
            case.config,
            temporal_weight=1e-8,
            exclude_single_outlier_view=True,
            outlier_view_heading_window_frames=8,
            outlier_view_heading_max_deg=45,
        ),
    )


def test_boundary_hold_and_outlier_gate_keep_their_independent_outputs() -> None:
    case = _build_boundary_outlier_case()
    without_hold = _without_boundary_hold(case)
    neither = _reconstruct(
        replace(
            without_hold,
            config=replace(without_hold.config, exclude_single_outlier_view=False),
        )
    )
    outlier_only = _reconstruct(without_hold)
    hold_only = _reconstruct(
        replace(
            case,
            geometry=_FakeGeometry(),
            config=replace(case.config, exclude_single_outlier_view=False),
        )
    )
    both = _reconstruct(case)

    assert not neither.smpl_valid[0, [13, 14]].any()
    assert neither.root_valid[0, 13] and not neither.root_valid[0, 14]
    np.testing.assert_array_equal(
        np.flatnonzero(outlier_only.smpl_valid[0] & ~neither.smpl_valid[0]), [13]
    )
    np.testing.assert_array_equal(
        np.flatnonzero(hold_only.smpl_valid[0] & ~neither.smpl_valid[0]), [14]
    )
    np.testing.assert_allclose(
        both.mesh_reprojection_px[0, [13, 14]], [12, 0], atol=1e-3
    )
    # A +100° hold would move the two-sided reference beyond the 45° gate.
    yaw_step = np.rad2deg(both.yaw[0, 14] - both.yaw[0, 13]) % 360
    assert yaw_step == pytest.approx(100, abs=1e-2)

    unchanged: NDArray[np.bool_] = np.ones(FRAMES, bool)
    unchanged[[13, 14]] = False
    expected_outputs = ((unchanged, neither), ([13], outlier_only), ([14], hold_only))
    for field in fields(ReconstructedPlayers):
        actual = getattr(both, field.name)
        if not isinstance(actual, np.ndarray):
            continue
        if field.name == "betas":
            assert actual.tobytes() == neither.betas.tobytes()
            continue
        for frames, expected in expected_outputs:
            expected_array = getattr(expected, field.name)
            assert actual[:, frames].tobytes() == expected_array[:, frames].tobytes(), (
                field.name, frames
            )


def test_outlier_gate_checks_the_heading_of_a_hold_before_accepting_it() -> None:
    case = _build_boundary_outlier_case()
    case.grouped.uv_px[0, 3, 14, 6, 0] += 32
    both = _reconstruct(case)
    assert both.root_valid[0, 14] and both.heading_valid[0, 14]
    assert not both.smpl_valid[0, 14]
    assert both.mesh_reprojection_px[0, 14] == pytest.approx(32, abs=1e-3)
    diagnostics = both.diagnostics["players"][str(IDENTITY)]
    assert diagnostics["mesh_reprojection_excluded_camera"] == {"13": "cam3"}
    assert diagnostics["mesh_reprojection_heading_rejections"]["14"] == {
        "reason": "heading_difference_exceeded",
        "difference_deg": pytest.approx(100, abs=1e-2),
        "previous_frame": 12,
        "next_frame": None,
    }


def test_trace_target_joints_use_nan_for_invalid_joints() -> None:
    case = _build_case()
    trace = _trace(case)
    expected_valid = case.skeleton.valid[0, trace.frames]
    assert not expected_valid.all()
    assert np.isnan(trace.target_joints[~expected_valid]).all()
    np.testing.assert_array_equal(
        trace.target_joints[expected_valid],
        case.skeleton.positions[0, trace.frames][expected_valid],
    )
    expected_weights = np.tile([45 / 116] * 5 + [45 / 58] * 12, (len(trace.frames), 1))
    expected_weights[~expected_valid] = 0
    np.testing.assert_allclose(trace.target_weights, expected_weights, atol=1e-7)


def test_trace_does_not_unload_or_mutate_inputs() -> None:
    case = _build_case()
    arrays = [
        case.skeleton.positions,
        case.skeleton.valid,
        case.skeleton.inliers,
        case.skeleton.reprojection_px,
        case.grouped.uv_px,
        case.grouped.confidence,
        case.grouped.visibility,
    ]
    for segment in case.recovered.bodies[0].segments:
        arrays.extend(
            [
                segment.source_frames,
                segment.parameters.body_pose,
                segment.parameters.global_orient,
                segment.parameters.betas,
                segment.parameters.transl,
            ]
        )
    originals = [array.copy() for array in arrays]
    trace = _trace(case)
    assert not case.geometry.unloaded
    for array, original in zip(arrays, originals, strict=True):
        np.testing.assert_array_equal(array, original)
    assert trace.valid.any()


def test_speed_rejection_is_visible_and_matches_reconstruction() -> None:
    case = _build_case()
    case = replace(
        case,
        config=replace(
            case.config,
            solver_method="window_then_whole",
            window_seconds=2 / 30,
            window_overlap_seconds=1 / 30,
        ),
    )
    case.skeleton.positions[0, 2] += np.array([20.0, 0, 0], np.float32)
    trace = _trace(case)
    players = _reconstruct(case)
    np.testing.assert_array_equal(trace.frames[trace.reasons == 6], [0, 1, 2])
    assert not trace.valid[trace.reasons == 6].any()
    np.testing.assert_array_equal(trace.valid, players.root_valid[0, trace.frames])
    np.testing.assert_array_equal(trace.reasons, players.root_reasons[0, trace.frames])
    np.testing.assert_array_equal(players.position[0, [0, 1, 2]], 0)
    np.testing.assert_array_equal(players.smpl_valid[0, [0, 1, 2]], False)
    assert (np.linalg.norm(trace.hip_position[trace.reasons == 6], axis=-1) > 0).all()
    first = players.diagnostics["players"][str(IDENTITY)]["intervals"][0]
    assert first["solver"]["attempts"][0]["final_solve"]["success"]
    assert first["validity"] == {
        "solver_valid_frames": 3,
        "root_valid_frames": 0,
        "heading_valid_frames": 0,
        "mesh_valid_frames": 0,
        "speed_rejected_frames": 3,
    }


def test_placement_artifact_keeps_rejected_interval_diagnostics(tmp_path: Path) -> None:
    case = _build_case()
    case.skeleton.positions[0, 1, :, 0] += 0.3
    case = replace(case, config=replace(case.config, max_nfev=1))
    codec = ArtifactCodec(BodyPlacementOutput)
    payload, arrays = codec.dump(BodyPlacementOutput(_reconstruct(case)), tmp_path)
    loaded = codec.load(
        json.loads(json.dumps(payload, allow_nan=False)), tmp_path, arrays
    ).players
    assert loaded is not None
    first, second = loaded.diagnostics["players"][str(IDENTITY)]["intervals"]
    assert first["status"] == "rejected"
    assert first["solver"]["attempts"][0]["final_solve"]["status"] == 0
    assert first["solver"]["initial_rotation"]["step_count"] == 2
    assert first["validity"]["solver_valid_frames"] == 0
    np.testing.assert_array_equal(
        loaded.root_reasons[0, :3], PlacementRejection.SOLVER_FAILED
    )
    assert second["validity"]["mesh_valid_frames"] == 2


def test_windowed_final_rotation_preserves_geometry_after_reload(
    tmp_path: Path,
) -> None:
    # The baseline court transform has independent expectations in
    # test_reconstruction_preserves_known_body_and_renderer_transform.
    baseline = _reconstruct(_build_case())
    case = _build_case(camera_quarter_turn=True)
    case = replace(
        case,
        config=replace(
            case.config,
            orientation_mode="final_rotation",
            solver_method="window_then_whole",
            window_seconds=2 / 30,
            window_overlap_seconds=1 / 30,
        ),
    )
    codec = ArtifactCodec(BodyPlacementOutput)
    payload, arrays = codec.dump(BodyPlacementOutput(_reconstruct(case)), tmp_path)
    loaded = codec.load(
        json.loads(json.dumps(payload, allow_nan=False)), tmp_path, arrays
    ).players
    assert loaded is not None
    for name in ("root_valid", "heading_valid", "smpl_valid", "root_reasons"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(baseline, name))
    for name in (
        "position",
        "yaw",
        "global_orient",
        "vertices_local",
        "body_pose",
        "betas",
    ):
        np.testing.assert_allclose(
            getattr(loaded, name), getattr(baseline, name), atol=2e-6
        )
    np.testing.assert_allclose(loaded.mesh_reprojection_px, 0, atol=1e-3)
    first = loaded.diagnostics["players"][str(IDENTITY)]["intervals"][0]["solver"]
    assert first["orientation_mode"] == "final_rotation"
    assert first["attempts"][0]["windows"]


@pytest.mark.parametrize(
    "orientation_weight", [None, 0.05, 0.20], ids=["B0", "R1", "R2"]
)
def test_placement_accepts_calibration_tolerance_after_body_rotation(
    monkeypatch: pytest.MonkeyPatch,
    orientation_weight: float | None,
) -> None:
    case = _build_case()
    stretch = 1.8e-5
    camera = replace(
        case.cameras[0], rotation=np.diag(np.sqrt([1 + stretch, 1 - stretch, 1]))
    )
    turn = Rotation.from_euler("z", np.pi / 4).as_matrix()
    composed = camera.rotation.T @ turn
    assert abs((composed.T @ composed)[0, 1]) > 1e-5
    recovered = case.recovered.bodies[0]
    segments = tuple(
        replace(
            segment,
            parameters=replace(
                segment.parameters,
                global_orient=np.tile(
                    np.array([0, 0, np.pi / 4], np.float32),
                    (len(segment.source_frames), 1),
                ),
            ),
        )
        for segment in recovered.segments
    )
    config = (
        case.config
        if orientation_weight is None
        else replace(
            case.config,
            orientation_mode="final_rotation",
            orientation_weight=orientation_weight,
        )
    )
    case = replace(
        case,
        cameras=(camera, case.cameras[1]),
        config=config,
        recovered=GVHMROutput((replace(recovered, segments=segments),)),
    )
    result = _reconstruct(case)
    assert result.root_valid[0, [0, 1, 2, 4, 5]].all()
    assert result.smpl_valid[0, [0, 1, 2, 4, 5]].all()
    first = result.diagnostics["players"][str(IDENTITY)]["intervals"][0]["solver"]
    assert first["attempts"][0]["final_rotation"]["step_count"] == 2
    if orientation_weight is None:

        def without_rotation_diagnostics(*args: Any, **kwargs: Any) -> Any:
            return fit_supported_track(*args, **{**kwargs, "source_rotations": None})

        monkeypatch.setattr(
            "src.tennis_scene.pipeline.components.body.reconstruction.fit_supported_track",
            without_rotation_diagnostics,
        )
        unprojected = _reconstruct(case)
        for name, value in vars(result).items():
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(
                    value, getattr(unprojected, name), err_msg=name
                )


def test_empty_recovered_body_keeps_the_existing_missing_output() -> None:
    case = _build_case()
    empty = GVHMROutput((RecoveredBody(IDENTITY, "cam0", ()),))
    trace = trace_player_placement(
        empty.bodies[0],
        case.skeleton,
        case.grouped,
        case.cameras,
        player=0,
        body=case.geometry,
        fps=case.raw.fps,
        reprojection_px=REPROJECTION_PX,
        placement_config=case.config,
    )
    assert trace.frames.size == 0
    assert trace.vertices_local.shape == (0, 0, 3)
    assert trace.scale is None
    assert trace.segment_camera_ids == ()
    assert not case.geometry.calls
    players = reconstruct_player_bodies(
        case.grouped,
        case.raw,
        case.skeleton,
        case.cameras,
        empty,
        body=case.geometry,
        reprojection_px=REPROJECTION_PX,
        placement_config=case.config,
    )
    assert players.vertices_local is None
    assert not players.root_valid.any()
    np.testing.assert_array_equal(players.root_reasons[0], np.ones(FRAMES, np.uint8))
    assert players.diagnostics["source_cameras"][str(IDENTITY)] == "cam0"
    assert str(IDENTITY) not in players.diagnostics["players"]


def _stage_recorder(case: _Case) -> StageRecorder:
    observed = case.grouped.raw_indices
    ambiguous = np.zeros_like(observed[:, 0], dtype=bool)
    clip = cast(
        PlacementClip,
        SimpleNamespace(
            source=SimpleNamespace(camera_ids=case.raw.camera_ids, fps=case.raw.fps),
            people=PlayerInputs(
                raw=case.raw,
                grouped=case.grouped,
                skeleton=case.skeleton,
                source_rows=observed,
                interpolated_joints=np.zeros_like(case.skeleton.valid),
                frame_ambiguous=ambiguous,
                id_ambiguous=ambiguous,
                sides=(0,) * len(observed),
            ),
            cameras=case.cameras,
            recovered=case.recovered,
            resolved_config=lambda config: config,
        ),
    )
    return StageRecorder(clip, input_support(clip, case.config), case.config)


def test_diagnostic_trace_edits_preserve_reconstructed_players() -> None:
    case = _build_case()
    expected = _reconstruct(case)
    recorder = _stage_recorder(case)

    def edit_snapshot(player: int, snapshot: PlacementTrace) -> None:
        assert type(snapshot) is PlacementTrace
        recorder(player, snapshot)
        with pytest.raises(ValueError, match="read-only"):
            snapshot.hip_position[0, 0] = 100
        for field in fields(PlacementTrace):
            value = getattr(snapshot, field.name)
            if isinstance(value, np.ndarray):
                assert not value.flags.writeable
                # Deliberately re-enable writes to verify the copy boundary too.
                value.setflags(write=True)
                value.fill(0)

    placed = _reconstruct(case, trace_sink=edit_snapshot)
    stages = recorder.finish(placed)
    keys = player_frame_keys(stages)
    assert keys[0, 0].item() == (0, 0.0, IDENTITY, 0)
    assert keys[0, 8].item() == (8, pytest.approx(8 / 30), IDENTITY, 1)
    assert stages["reference_heading_rad"][0, 0] == pytest.approx(0.0)
    assert stages["heading_score_mask"][0, 0]
    assert stages["reference_heading_reason"][0, 3] == HeadingReason.TORSO_MISSING
    assert np.isnan(stages["reference_heading_rad"][0, 3])
    assert np.isnan(
        stages["final_heading_rad"][0, 0]
    )  # The fitted SMPL +Z stays vertical.
    for name, original in (
        ("root_valid", expected.root_valid),
        ("heading_valid", expected.heading_valid),
        ("mesh_valid", expected.smpl_valid),
        ("root_reason", expected.root_reasons),
    ):
        np.testing.assert_array_equal(stages[name], original, err_msg=name)
        stages[name][...] = 0 if name != "root_reason" else 255

    for field in fields(ReconstructedPlayers):
        original = getattr(expected, field.name)
        if isinstance(original, np.ndarray):
            np.testing.assert_array_equal(
                getattr(placed, field.name), original, err_msg=field.name
            )


def _two_player_heading_case() -> _Case:
    case = _build_case()
    ids = np.array([83, IDENTITY], np.int64)
    tilt = Rotation.from_euler("x", 30, degrees=True)
    final = (
        Rotation.from_euler("z", [[90], [-30]], degrees=True).as_matrix()
        @ tilt.as_matrix()
    )
    hip_local = np.array([0, 0, 1])
    hips = np.array([[1.5, -2, 1.25], [-2, 1.5, 1.25]])
    joints = (
        1.25 * ((JOINTS - hip_local) @ final.transpose(0, 2, 1)) + hips[:, None]
    ).astype(np.float32)
    target = np.repeat(joints[:, None], FRAMES, axis=1)
    uv = np.stack(
        [camera.project(target)[0] for camera in case.cameras], axis=1
    ).astype(np.float32)
    inliers = np.ones(uv.shape[:-1], bool)
    raw_indices = np.broadcast_to(
        np.arange(2, dtype=np.int64)[:, None, None], uv.shape[:3]
    ).copy()
    confidence = np.full(inliers.shape, 0.9, np.float32)
    grouped = GroupedObservations(ids, uv, confidence, inliers.copy(), raw_indices)
    raw = replace(
        case.raw,
        uv_px=uv.transpose(1, 2, 0, 3, 4),
        confidence=confidence.transpose(1, 2, 0, 3),
        observed=np.ones((2, FRAMES, 2), bool),
        local_track_ids=np.tile(ids, (2, 1)),
        boxes_xys=np.zeros((2, FRAMES, 2, 3), np.float32),
    )
    skeleton = PlayerSkeleton(
        target,
        np.ones(target.shape[:-1], bool),
        np.zeros(target.shape[:-1], np.uint8),
        inliers,
        np.full(inliers.shape, 2, np.float32),
    )
    (source,) = case.recovered.bodies
    timelines = (([0, 5], [8, 11, 13]), ([0, 1], [2, 7, 12]))
    bodies = []
    for raw_id, timeline in zip(ids, timelines, strict=True):
        segments = tuple(
            replace(
                segment,
                source_frames=np.asarray(samples, dtype=np.int64),
                parameters=replace(
                    segment.parameters,
                    global_orient=np.tile(tilt.as_rotvec(), (len(samples), 1)).astype(
                        np.float32
                    ),
                ),
            )
            for segment, samples in zip(source.segments, timeline, strict=True)
        )
        bodies.append(replace(source, person_id=int(raw_id), segments=segments))
    return replace(
        case,
        skeleton=skeleton,
        grouped=grouped,
        raw=raw,
        recovered=GVHMROutput(tuple(bodies)),
    )


def test_stage_reference_rows_join_to_final_rotation_on_native_keys() -> None:
    case = _two_player_heading_case()
    recorder = _stage_recorder(case)
    stages = recorder.finish(_reconstruct(case, trace_sink=recorder))
    keys = player_frame_keys(stages)
    assert keys.dtype.names == ("frame", "time_s", "raw_player_id", "body_segment_id")
    angles = np.column_stack(
        [
            stages[name].ravel()
            for name in (
                "reference_heading_rad",
                "reference_hip_heading_rad",
                "reference_shoulder_heading_rad",
            )
        ]
    )
    reference_rows = {
        key.item(): angle for key, angle in zip(keys.ravel(), angles, strict=True)
    }
    assert len(reference_rows) == 2 * FRAMES

    # Build the rotation-side keys from the fixture timeline, independently of
    # the keys emitted with the reference rows. Frame 2 spans two segment IDs.
    for player, frame, raw_id, segment, expected_deg in (
        (0, 2, 83, 0, 0),
        (1, 2, IDENTITY, 1, -120),
        (0, 9, 83, 1, 0),
        (1, 9, IDENTITY, 1, -120),
    ):
        key = (frame, frame / 30, raw_id, segment)
        assert stages["root_valid"][player, frame]
        rotation = stages["final_root_body_to_court"][player, frame]
        final_deg = np.rad2deg(np.arctan2(rotation[1, 2], rotation[0, 2]))
        assert final_deg == pytest.approx(expected_deg, abs=1e-4), key
        np.testing.assert_allclose(
            np.rad2deg(reference_rows[key]),
            [final_deg] * 3,
            atol=1e-4,
            rtol=0,
            err_msg=str(key),
        )


def test_stage_recording_uses_applied_refit_after_segment_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _two_player_heading_case()
    case = replace(
        case,
        config=replace(
            case.config,
            gvhmr_flip_refit_seed_deg=85,
            gvhmr_flip_refit_grow_deg=85,
            gvhmr_flip_refit_max_deg=45,
            gvhmr_flip_refit_sigma_deg=10,
        ),
    )
    refit_yaw_deg = np.array([84.0, 86.0, 87.0, 87.0, 87.0, 87.0])
    refit_hips = np.tile([1.52, -2.0, 1.25], (6, 1))

    def local_fit(
        start: int, stop: int, *_args: Any, **_kwargs: Any
    ) -> tuple[NDArray[np.float64] | None, dict[str, bool]]:
        if (start, stop) != (8, 14):
            return None, {"success": False}
        return np.column_stack((np.deg2rad(refit_yaw_deg), refit_hips)).ravel(), {
            "success": True
        }

    monkeypatch.setattr(reconstruction, "fit_flip_window", local_fit)
    recorder = _stage_recorder(case)
    placed = _reconstruct(case, trace_sink=recorder)
    stages = recorder.finish(placed)
    rows = (0, slice(8, 14))
    assert placed.smpl_valid[rows].all()
    np.testing.assert_allclose(
        np.rad2deg(placed.yaw[rows]), refit_yaw_deg, atol=1e-5, rtol=0
    )
    np.testing.assert_allclose(
        stages["final_root_body_to_court"][rows],
        stages["renderer_root_body_to_court"][rows],
        atol=1e-6,
        rtol=0,
    )
    np.testing.assert_allclose(stages["hip_position_court_m"][rows], refit_hips)
    # The tilted source faces -Y. The first two steps after the gap are +2° and +1°.
    np.testing.assert_allclose(
        np.rad2deg(stages["final_heading_rad"][rows]), refit_yaw_deg - 90, atol=1e-5
    )
    assert np.isnan(stages["final_step_rad"][0, 8])
    assert stages["final_angular_velocity_z_rad_s"][0, 9] == pytest.approx(
        np.deg2rad(2) * case.raw.fps
    )
    assert stages["final_angular_acceleration_z_rad_s2"][0, 9] == pytest.approx(
        np.deg2rad(-1) * case.raw.fps**2
    )
