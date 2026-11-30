"""Placement traces and scene bodies obey independent metric and mask contracts."""

from __future__ import annotations

import json
from collections.abc import Callable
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


def _build_case(*, camera_quarter_turn: bool = False) -> _Case:
    intrinsic = np.array([[800.0, 0, 640.0], [0, 800.0, 360.0], [0, 0, 1.0]])
    first_rotation = (
        np.array([[0.0, -1, 0], [1.0, 0, 0], [0, 0, 1]])
        if camera_quarter_turn
        else np.eye(3)
    )
    cameras = (
        PinholeCamera("cam0", intrinsic, first_rotation, np.array([0.0, 0, 8])),
        PinholeCamera(
            "cam1",
            intrinsic,
            Rotation.from_euler("y", 0.4).as_matrix(),
            np.array([0.5, 0, 8.0]),
        ),
    )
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
    uv: NDArray[np.float32] = np.zeros((1, 2, FRAMES, 17, 2), np.float32)
    for view, camera in enumerate(cameras):
        projected, front = camera.project(target.astype(np.float64))
        assert front[valid].all()
        uv[0, view, valid] = projected[valid]
    inliers = np.broadcast_to(valid[None, None], (1, 2, FRAMES, 17)).copy()
    confidence = np.where(inliers, np.array([0.8, 1.0])[None, :, None, None], 0).astype(
        np.float32
    )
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
        np.zeros((1, 2, FRAMES), np.int64),
    )
    raw = ObjectObservations(
        ("cam0", "cam1"),
        (1280, 720),
        30.0,
        np.zeros((2, FRAMES, 1, 17, 2), np.float32),
        np.zeros((2, FRAMES, 1, 17), np.float32),
        np.ones((2, FRAMES, 1), bool),
        np.zeros((2, 1), np.int64),
        np.zeros((2, FRAMES, 1, 3), np.float32),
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
) -> ReconstructedPlayers:
    return reconstruct_player_bodies(
        case.grouped,
        case.raw,
        case.skeleton,
        case.cameras,
        case.recovered,
        body=case.geometry,
        reprojection_px=REPROJECTION_PX,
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
