"""Guard circuit heading, gap eligibility and separate artifact publication."""

from dataclasses import replace
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.tennis_scene.multiview_tracking.schema import NODE as TRACK_NODE
from src.tennis_scene.multiview_tracking.schema import SCHEMA as TRACK_SCHEMA
from src.tennis_scene.multiview_tracking.schema import VERSION as TRACK_VERSION
from src.tennis_scene.multiview_tracking.schema import (
    PlayerDecision,
    PlayerSelection,
    PoseTracks,
    SampleEvent,
    TrackEnd,
)
from src.tennis_scene.pipeline.components.body.types import BodyParameters
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.player_motion_refinement.artificial import (
    artificial_metrics,
    artificial_windows,
)
from src.tennis_scene.player_motion_refinement.component import (
    RefinementInputs,
    refine_player_motion,
)
from src.tennis_scene.player_motion_refinement.contracts import (
    LOCAL_JOINTS,
    BodyModelIdentity,
    GapRejection,
    HeadingWindowConfig,
    Method,
    MotionProvenance,
    OneEuroConfig,
    Origin,
    RawEvidence,
    RefinementConfig,
    Timeline,
    TrackSupport,
)
from src.tennis_scene.player_motion_refinement.geometry import (
    MeshGeometry,
    native_smpl_parameters,
)
from src.tennis_scene.player_motion_refinement.heading import (
    UPRIGHT,
    forward_angle,
    one_euro,
    render_rotation,
    slerp,
    window_heading,
    wrap,
    z_rotation,
)
from src.tennis_scene.player_motion_refinement.metrics import (
    fixed_reprojection,
    natural_metrics,
    reprojection_metrics,
)
from src.tennis_scene.player_motion_refinement.refine import (
    MotionSupport,
    SavedState,
    refine_state,
)
from src.tennis_scene.player_motion_refinement.storage import (
    publish_motion,
    read_motion,
)
from src.tennis_scene.player_motion_refinement.v5_replay import (
    ReplayClip,
    _Artifact,
    _tracking,
    read_manifest,
)
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import json_value


def test_one_euro_crosses_pi_using_real_intervals_and_is_causal() -> None:
    angles = np.deg2rad([179.0, -179.0, -170.0])
    times = np.array([0.0, 0.01, 0.06])
    config = OneEuroConfig(1.0, 0.0)
    output = one_euro(angles, times, config)
    a, b = [2 * np.pi * dt / (1 + 2 * np.pi * dt) for dt in (0.01, 0.05)]
    first = 179 + 2 * a
    np.testing.assert_allclose(np.rad2deg(output[:2]), [179, first])
    np.testing.assert_allclose(
        np.rad2deg(wrap(output[2:])), [first + b * (190 - first) - 360]
    )
    np.testing.assert_array_equal(output[:2], one_euro(angles[:2], times[:2], config))


def test_circular_window_preserves_fast_angular_velocity_with_irregular_dt() -> None:
    times = np.r_[0.0, np.cumsum(np.tile([0.013, 0.017, 0.021, 0.014], 4))]
    heading = wrap(np.deg2rad(154) + 6.2 * times)
    result, left, right = window_heading(
        heading, times, np.ones_like(times), HeadingWindowConfig(window_s=0.30)
    )
    np.testing.assert_allclose(wrap(heading - result), 0, atol=1e-8)
    assert np.max(times[right] - times) <= 0.15 + 1e-12
    assert np.max(times - times[left]) <= 0.15 + 1e-12
    spike = heading.copy()
    center = len(times) // 2
    spike[center] += 0.8
    weights = np.ones_like(times)
    weights[center] = 0.08
    robust, _, _ = window_heading(
        spike, times, weights, HeadingWindowConfig(window_s=0.30)
    )
    assert abs(wrap(np.asarray(robust[center] - heading[center]))) < 0.20


def test_slerp_quaternion_sign_and_short_arc() -> None:
    left = Rotation.from_euler("z", 179, degrees=True)
    right = Rotation.from_euler("z", -179, degrees=True)
    np.testing.assert_allclose(
        slerp(left, Rotation.from_quat(-right.as_quat()), np.array([0.5])).as_matrix(),
        np.diag([-1.0, -1.0, 1.0])[None],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        slerp(
            left, Rotation.from_quat(-left.as_quat()), np.array([0.25, 0.75])
        ).as_matrix(),
        np.repeat(left.as_matrix()[None], 2, axis=0),
        atol=1e-12,
    )


class ToyBody:
    def reconstruct(self, smpl_params: dict[str, torch.Tensor]) -> torch.Tensor:
        pose = smpl_params["body_pose"].numpy()
        pivot = np.array([0.4, 0.2, -0.3])
        tip = Rotation.from_rotvec(pose[:, :3]).apply([1.0, 0.0, 0.0])
        vertices = np.stack((np.broadcast_to(pivot, tip.shape), pivot + tip), axis=1)
        return torch.tensor(vertices, dtype=torch.float32)


@pytest.fixture
def example() -> tuple[RefinementInputs, MeshGeometry]:
    frames: NDArray[np.int64] = np.arange(48, dtype=np.int64)
    fps = 60000 / 1001
    cameras = ("left", "middle", "right")
    timeline = Timeline(
        "video_000/clip_033",
        fps,
        cameras,
        frames,
        frames / fps,
        frames[:, None] + np.array([1021, 1300, 2310]),
        52.0,
    )
    shape = (1, len(frames))
    yes: NDArray[np.bool_] = np.ones(shape, bool)
    no: NDArray[np.bool_] = np.zeros(shape, bool)
    bounds: NDArray[np.bool_] = np.zeros(len(frames), bool)
    track = TrackSupport(
        np.full(shape, 3, np.int32),
        yes.copy(),
        yes.copy(),
        no.copy(),
        no.copy(),
        no.copy(),
        np.zeros(shape, np.int32),
        np.zeros(shape, np.int32),
        np.stack((frames, frames), -1)[None],
        bounds.copy(),
        bounds.copy(),
    )
    support = MotionSupport(
        timeline,
        track,
        np.ones((*shape, len(cameras)), bool),
        np.ones(shape, np.float64),
        np.array([1.5]),
    )
    root = np.stack(
        (1 + frames * 0.04, -0.7 + frames * 0.01, np.ones_like(frames)), -1
    )[None].astype(np.float32)
    yaw = np.deg2rad(np.clip(frames - 8, 0, 14) * 90 / 14)
    tilt = Rotation.from_rotvec([0.13, -0.08, 0.06]).as_matrix()
    rotation = (z_rotation(yaw) @ UPRIGHT @ tilt)[None]
    pose: NDArray[np.float32] = np.zeros((*shape, len(LOCAL_JOINTS) * 3), np.float32)
    pose[0, :, 2] = np.deg2rad(np.clip(frames - 10, 0, 2) * 45)
    saved = SavedState(
        root, rotation, pose, yes.copy(), yes.copy(), yes.copy(), no.copy()
    )
    model_id = BodyModelIdentity(
        "toy", {"body": "a" * 64}, "c" * 64, 2, 0, LOCAL_JOINTS
    )
    geometry = MeshGeometry(
        model_id,
        ToyBody(),
        np.tile(np.array([0, 1], np.float32), (17, 1)),
        np.array([1, 0], np.float32),
    )
    betas: NDArray[np.float32] = np.zeros((1, 10), np.float32)
    vertices = geometry.local_mesh(
        pose[0], np.repeat(betas, len(frames), 0), np.full(len(frames), 1.5)
    )[None]
    raw = RawEvidence(
        yes.copy(),
        yes.copy(),
        yes.copy(),
        yes.copy(),
        np.zeros(shape, np.uint8),
        np.zeros(shape, np.float32),
        40.0,
        np.zeros((*shape, 17, 3), np.float32),
        np.ones((*shape, 17), bool),
        np.zeros((*shape, 17), np.uint8),
        np.ones((*shape, 3, 17), bool),
        np.full((*shape, 3, 17), 0.9, np.float32),
        np.zeros((*shape, 3, 17), np.float32),
    )
    provenance = MotionProvenance(
        "a" * 64,
        "b" * 64,
        "c" * 64,
        "d" * 64,
        "e" * 64,
        "event_detection",
        {"event_detection": {"artifact_id": "f" * 64, "sha256": "1" * 64}},
        "2" * 40,
        "3" * 64,
        {"reference_camera": "left"},
        model_id,
    )
    return RefinementInputs(
        np.array([7], np.int64), saved, support, raw, betas, vertices, provenance
    ), geometry


def test_one_euro_preserves_fast_turn_tilt_and_shared_transform(
    example: tuple[RefinementInputs, MeshGeometry],
) -> None:
    inputs, geometry = example
    result = refine_player_motion(
        inputs, geometry, RefinementConfig(heading="one_euro")
    )
    rotation = result.state.rotation[0]
    np.testing.assert_allclose(
        rotation[:, 2], inputs.saved.rotation[0, :, 2], atol=1e-12
    )
    lag = wrap(result.forward_heading_rad[0] - forward_angle(inputs.saved.rotation[0]))
    assert np.max(np.abs(np.rad2deg(lag[9:24]))) < 30
    assert abs(lag[30]) < np.deg2rad(7)
    assert np.count_nonzero(result.state.heading.origin == Origin.corrected) > 5
    frames = result.timeline.frames
    np.testing.assert_array_equal(
        result.state.heading.latest_refinement_frame[0], frames
    )
    np.testing.assert_allclose(
        render_rotation(result.render_yaw_rad[0], result.render_compensation[0]),
        rotation,
        atol=2e-7,
    )
    np.testing.assert_array_equal(result.state.root_m, inputs.saved.root_m)
    np.testing.assert_array_equal(result.state.local_pose, inputs.saved.local_pose)
    np.testing.assert_allclose(
        result.mesh_court(0, frames)[:, 1], result.joints_court[0, :, 0], atol=1e-7
    )


def _gap(
    saved: SavedState, start: int, stop: int, *, pose_only: bool = False
) -> SavedState:
    root, heading, pose = (
        saved.root_valid.copy(),
        saved.heading_valid.copy(),
        saved.pose_valid.copy(),
    )
    pose[:, start:stop] = False
    if not pose_only:
        root[:, start:stop] = False
        heading[:, start:stop] = False
    return replace(saved, root_valid=root, heading_valid=heading, pose_valid=pose)


@pytest.mark.parametrize(
    ("length", "fillable"), [(1, True), (12, True), (13, False), (30, False)]
)
def test_c1_limits_count_of_missing_frames(
    example: tuple[RefinementInputs, MeshGeometry],
    length: int,
    fillable: bool,
) -> None:
    inputs, _ = example
    start, stop = 9, 9 + length
    state = refine_state(
        _gap(inputs.saved, start, stop), inputs.support, RefinementConfig(gap="linear")
    )
    interval = (0, slice(start, stop))
    assert bool(state.mesh_valid[interval].all()) is fillable
    assert (state.pose.missing_frames[interval] == length).all()
    if fillable:
        np.testing.assert_allclose(
            state.root_m[interval], inputs.saved.root_m[interval], atol=1e-7
        )
        np.testing.assert_array_equal(
            state.root.anchor_frames[0, start], [start - 1, stop]
        )
        assert state.heading.latest_refinement_frame[0, start] == stop
    else:
        assert state.root.rejection[0, start] == GapRejection.gap_limit


@pytest.mark.parametrize(
    ("field", "reason"),
    [
        ("global_id", GapRejection.identity),
        ("fragment_join", GapRejection.identity),
        ("body_segment", GapRejection.body_segment),
        ("body_camera", GapRejection.body_segment),
        ("exit_risk", GapRejection.exit_risk),
        ("cut_before", GapRejection.scene_cut),
        ("court_break_before", GapRejection.court_discontinuity),
    ],
)
def test_c1_rejects_conflicting_boundary(
    example: tuple[RefinementInputs, MeshGeometry],
    field: str,
    reason: GapRejection,
) -> None:
    inputs, _ = example
    track = inputs.support.tracks
    changed = getattr(track, field).copy()
    changed[..., 12] = 1
    support = replace(inputs.support, tracks=replace(track, **{field: changed}))
    state = refine_state(
        _gap(inputs.saved, 11, 13, pose_only=True),
        support,
        RefinementConfig(gap="linear"),
    )
    assert (state.pose.rejection[0, 11:13] == reason).all()
    assert state.root.valid[0, 11:13].all()
    assert not state.mesh_valid[0, 11:13].any()


def test_c1_rejects_clip_edges_and_discontinuous_source_frame(
    example: tuple[RefinementInputs, MeshGeometry],
) -> None:
    inputs, _ = example
    saved = _gap(_gap(_gap(inputs.saved, 0, 1), 20, 22), 47, 48)
    source = inputs.support.timeline.source_frames.copy()
    source[21:, 0] += 1
    support = replace(
        inputs.support, timeline=replace(inputs.support.timeline, source_frames=source)
    )
    state = refine_state(saved, support, RefinementConfig(gap="linear"))
    np.testing.assert_array_equal(
        state.pose.rejection[0, [0, 20, 21, 47]],
        [
            GapRejection.clip_edge,
            GapRejection.source_discontinuity,
            GapRejection.source_discontinuity,
            GapRejection.clip_edge,
        ],
    )


def test_gp_can_use_local_curvature_and_preserves_raw_root(
    example: tuple[RefinementInputs, MeshGeometry],
) -> None:
    inputs, _ = example
    root = inputs.saved.root_m.copy()
    root[0, :, 1] = 0.005 * (inputs.support.timeline.frames - 21) ** 2
    saved = _gap(replace(inputs.saved, root_m=root), 18, 25)
    gp = refine_state(saved, inputs.support, RefinementConfig(gap="gaussian_process"))
    linear = refine_state(saved, inputs.support, RefinementConfig(gap="linear"))
    np.testing.assert_array_equal(gp.root_m[saved.root_valid], root[saved.root_valid])
    assert gp.root.method[0, 21] == Method.gaussian_process
    assert abs(gp.root_m[0, 21, 1]) < linear.root_m[0, 21, 1]
    np.testing.assert_array_equal(gp.root.anchor_frames[0, 21], [17, 25])
    assert gp.root.latest_refinement_frame[0, 21] == 31


def test_tracking_adapter_rejects_unobserved_frame_inside_views(
    example: tuple[RefinementInputs, MeshGeometry], tmp_path: Path
) -> None:
    inputs, _ = example
    timeline = inputs.support.timeline
    frames = timeline.frames
    count, missing = len(frames), 11
    observed = frames != missing
    rows = np.repeat(
        np.where(observed, 0, -1)[:, None], len(timeline.camera_ids), axis=1
    )
    torso = np.tile(np.array([0.0, 0.1, 1.0], np.float32), (count, 1))
    torso[[missing - 1, missing + 1], 0] = [-0.48, 0.48]
    midpoint = torso[[missing - 1, missing + 1]].mean(axis=0, keepdims=True)
    intrinsic = np.array([[1000.0, 0.0, 500.0], [0.0, 1000.0, 500.0], [0.0, 0.0, 1.0]])
    for camera_id, offset in zip(timeline.camera_ids[:2], [-0.1, 0.1], strict=True):
        camera = PinholeCamera(
            camera_id, intrinsic, np.eye(3), np.array([offset, 0.0, 0.0])
        )
        pixel, front = camera.project(midpoint)
        assert front.item() and ((pixel > 50) & (pixel < 950)).all()
    event: NDArray[np.uint8] = np.full(count, SampleEvent.OBSERVED, np.uint8)
    event[[0, missing, missing + 1]] = [
        SampleEvent.BORN,
        SampleEvent.OCCLUDED,
        SampleEvent.REAPPEARED,
    ]
    measured = np.repeat(observed[:, None], 17, axis=1)
    clear: NDArray[np.bool_] = np.zeros(count, bool)
    saved_tracks = PoseTracks(
        camera_ids=timeline.camera_ids,
        frame_offsets=np.arange(count + 1, dtype=np.int64),
        track_ids=np.zeros(count, np.int64),
        candidate_indices=np.where(observed, frames - (frames > missing), -1),
        source_rows=rows,
        positions_m=np.repeat(torso[:, None], 17, axis=1),
        measured_joints=measured,
        predicted_joints=~measured,
        torso_m=torso,
        velocity_mps=np.zeros_like(torso),
        velocity_valid=clear,
        event=event,
        frame_competing=clear,
        frame_gap=np.zeros(count, np.float32),
        frame_ambiguous=clear,
        temporal_margin=np.full(count, -1, np.float32),
        id_ambiguous=clear,
        end_frames=np.array([count], np.int64),
        end_reasons=np.array([TrackEnd.CLIP_BOUNDARY], np.uint8),
        selection=PlayerSelection(
            1,
            1,
            (
                PlayerDecision(
                    count - 1, count - 1, (0, count - 1), 0, 1, 0.0, 0, 1.0, "selected"
                ),
            ),
        ),
    )
    store = ClipStore(
        tmp_path,
        {
            "clip_id": timeline.clip_id,
            "videos": [{"camera_id": camera} for camera in timeline.camera_ids],
        },
    )
    ref = store.publish(
        TRACK_NODE,
        saved_tracks,
        ArtifactCodec(PoseTracks),
        schema=TRACK_SCHEMA,
        version=TRACK_VERSION,
        identity={},
        dependencies={},
        provenance={"fragment_integration": {"slots": [{"track_id": 0, "joins": []}]}},
    )
    artifact = _Artifact(
        tmp_path,
        json_value(ref),
        TRACK_NODE,
        store.source_key,
        (TRACK_SCHEMA, TRACK_VERSION),
    )
    tracked, present, joins, exit_risk = _tracking(
        timeline,
        np.array([0], np.int64),
        artifact,
        rows[None],
        (clear[None], clear[None]),
    )
    np.testing.assert_array_equal(tracked[0], observed)
    assert present.all() and not joins.any()
    assert np.flatnonzero(exit_risk[0]).tolist() == [missing]
    support = replace(
        inputs.support,
        tracks=replace(
            inputs.support.tracks,
            track_observed=tracked,
            track_present=present,
            fragment_join=joins,
            exit_risk=exit_risk,
        ),
    )
    saved = _gap(inputs.saved, missing, missing + 1)
    for config in (
        RefinementConfig(gap="linear"),
        RefinementConfig(gap="gaussian_process"),
    ):
        state = refine_state(saved, support, config)
        for evidence in (state.root, state.heading, state.pose):
            assert not evidence.valid[0, missing]
            assert evidence.rejection[0, missing] == GapRejection.exit_risk


@pytest.mark.parametrize(
    ("gap", "late_root_frame"), [("linear", 22), ("gaussian_process", 28)]
)
def test_overlapping_gaps_record_gate_and_gp_lookahead(
    example: tuple[RefinementInputs, MeshGeometry],
    tmp_path: Path,
    gap: Literal["linear", "gaussian_process"],
    late_root_frame: int,
) -> None:
    inputs, geometry = example
    saved = _gap(inputs.saved, 10, 22, pose_only=True)
    saved.root_valid[0, [10, 21]] = False
    saved.heading_valid[0, 15:17] = False
    inputs = replace(
        inputs,
        saved=saved,
        raw=replace(
            inputs.raw,
            root_valid=saved.root_valid,
            heading_valid=saved.heading_valid,
            mesh_valid=saved.pose_valid,
        ),
    )
    result = refine_player_motion(inputs, geometry, RefinementConfig(gap=gap))
    timeline = result.timeline
    store = ClipStore(
        tmp_path,
        {
            "clip_id": timeline.clip_id,
            "videos": [{"camera_id": camera} for camera in timeline.camera_ids],
        },
    )
    loaded = read_motion(tmp_path, publish_motion(store, result))
    assert loaded.state.mesh_valid.all()
    np.testing.assert_array_equal(
        loaded.state.root.anchor_frames[0, [10, 21]], [[9, 11], [20, 22]]
    )
    np.testing.assert_array_equal(loaded.state.heading.anchor_frames[0, 15], [14, 17])
    for evidence, targets, expected in (
        (loaded.state.root, [10, 21], [22, late_root_frame]),
        (loaded.state.heading, [15, 16], [22, 22]),
        (loaded.state.pose, [10, 21], [22, 22]),
    ):
        np.testing.assert_array_equal(
            evidence.latest_refinement_frame[0, targets], expected
        )
        np.testing.assert_array_equal(
            evidence.latest_source_frame[0, targets], expected
        )

    visible = inputs.raw.inlier_views
    uv: NDArray[np.float32] = np.zeros((*visible.shape, 2), np.float32)
    clip = ReplayClip(inputs, {}, {}, (), uv, visible)
    delays = natural_metrics(clip, loaded)["additional_future_seconds"]
    fps = timeline.fps
    assert delays["root"]["max"] == pytest.approx(12 / fps)
    assert delays["root"]["rms"] == pytest.approx(
        np.hypot(12, late_root_frame - 21) / (fps * np.sqrt(len(timeline.frames)))
    )
    assert delays["heading"]["max"] == pytest.approx(7 / fps)
    assert delays["pose"]["max"] == pytest.approx(12 / fps)


def test_pose_only_regenerates_consistent_mesh_and_roundtrips_provenance(
    example: tuple[RefinementInputs, MeshGeometry],
    tmp_path: Path,
) -> None:
    inputs, geometry = example
    saved = _gap(inputs.saved, 11, 12, pose_only=True)
    mesh = inputs.raw.mesh_valid.copy()
    mesh[0, 11] = False
    diagnostics = inputs.raw.mesh_reprojection_px.copy()
    diagnostics[0, 11] = 49
    raw = replace(inputs.raw, mesh_valid=mesh, mesh_reprojection_px=diagnostics)
    vertices = inputs.saved_vertices.copy()
    vertices[0, 11] = 0
    for record in (raw, saved):
        for value in vars(record).values():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
    vertices.flags.writeable = False
    inputs = replace(inputs, saved=saved, raw=raw, saved_vertices=vertices)
    config = RefinementConfig(gap="linear", one_euro=OneEuroConfig(1, 0))
    result = refine_player_motion(inputs, geometry, config)
    np.testing.assert_array_equal(result.state.root_m, saved.root_m)
    np.testing.assert_array_equal(result.state.rotation, saved.rotation)
    np.testing.assert_allclose(
        result.vertices_local[0, 11, 1],
        [1.5 / np.sqrt(2), 1.5 / np.sqrt(2), 0],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        result.mesh_court(0, np.array([11]))[:, 1],
        result.joints_court[0, 11, 0][None],
        atol=1e-7,
    )
    assert result.state.pose.origin[0, 11] == Origin.interpolated
    assert result.state.heading.origin[0, 11] == Origin.observed_supported
    assert result.raw.mesh_reprojection_px[0, 11] == 49
    assert not inputs.raw.mesh_valid[0, 11]
    assert not inputs.saved.pose_valid[0, 11]
    assert not inputs.saved_vertices[0, 11].any()
    assert not inputs.raw.observed_coco17.any()
    assert inputs.raw.observed_coco17_valid.all()
    store = ClipStore(
        tmp_path,
        {
            "clip_id": result.timeline.clip_id,
            "videos": [{"camera_id": camera} for camera in result.timeline.camera_ids],
        },
    )
    ref = publish_motion(store, result)
    loaded = read_motion(tmp_path, ref)
    assert ref.schema == "refined_player_motion" and ref.version == 1
    assert loaded.provenance == result.provenance
    assert (
        loaded.config == config and type(loaded.config.one_euro.min_cutoff_hz) is float
    )
    np.testing.assert_array_equal(loaded.state.pose.origin, result.state.pose.origin)
    np.testing.assert_array_equal(loaded.state.mesh_valid, result.state.mesh_valid)
    np.testing.assert_array_equal(loaded.vertices_local, result.vertices_local)
    with pytest.raises(ValueError, match="provenance"):
        replace(
            result.state.pose,
            origin=np.full(result.state.pose.origin.shape, Origin.predicted, np.uint8),
        ).validate((1, 48), 3)


def test_gvhmr_pose_expands_to_named_smpl_hand_slots() -> None:
    pose = np.linspace(-0.5, 0.5, 63, dtype=np.float32)[None]
    body = BodyParameters(
        pose,
        np.ones((1, 3), np.float32),
        np.zeros((1, 10), np.float32),
        np.zeros((1, 3), np.float32),
    )
    native = native_smpl_parameters(body)
    assert native.body_pose.shape == (1, 69)
    np.testing.assert_array_equal(native.body_pose[:, :63], pose)
    assert not native.body_pose[:, 63:].any()
    with pytest.raises(TypeError, match="GVHMR"):
        native_smpl_parameters(native)


def test_artificial_replay_keeps_fixed_windows_and_reports_coverage(
    example: tuple[RefinementInputs, MeshGeometry],
) -> None:
    inputs, geometry = example
    cameras = tuple(
        PinholeCamera(camera, np.eye(3), np.eye(3), np.array([0.0, 0.0, 2.0]))
        for camera in inputs.support.timeline.camera_ids
    )
    uv: NDArray[np.float32] = np.zeros((1, 48, 3, 17, 2), np.float32)
    clip = ReplayClip(inputs, {}, {}, cameras, uv, inputs.raw.inlier_views)
    windows = artificial_windows(clip)
    assert len(windows) == 1 and windows[0].start == 0 and windows[0].stop == 44
    baseline = artificial_metrics(clip, geometry, RefinementConfig(), windows, 27)
    linear = artificial_metrics(
        clip, geometry, RefinementConfig(gap="linear"), windows, 27
    )
    gp = artificial_metrics(
        clip, geometry, RefinementConfig(gap="gaussian_process"), windows, 27
    )
    assert [
        (c["case"], c["injection_frames"], c["heading_sign"]) for c in baseline["cases"]
    ] == [
        (c["case"], c["injection_frames"], c["heading_sign"]) for c in linear["cases"]
    ]
    assert len(linear["cases"]) == 17
    assert gp["groups"]["all_missing/12"]["maximum_additional_future_s"][
        "root"
    ] == pytest.approx((12 + 6) / inputs.support.timeline.fps)
    assert (
        baseline["groups"]["all_missing/12"]["distributions"]["root_error_m"]["n"] == 0
    )
    assert (
        linear["groups"]["all_missing/12"]["coverage"]["mesh_available"]["available"]
        == 12
    )
    assert (
        linear["groups"]["all_missing/30"]["coverage"]["mesh_available"]["available"]
        == 0
    )
    assert (
        linear["groups"]["all_missing/12"]["distributions"]["root_error_m"]["p95"]
        < 1e-6
    )
    assert baseline["groups"]["heading_reversal/1"]["distributions"][
        "heading_error_rad"
    ]["median"] == pytest.approx(np.pi)

    motion = refine_player_motion(inputs, geometry, RefinementConfig())
    residual = fixed_reprojection(clip, motion)
    common = np.isfinite(residual)
    common[0, 10] = False
    stats = reprojection_metrics(residual, common, uv.size // 2)
    assert stats["fixed_points"] - stats["common_points_px"]["n"] == 3 * 17
    assert stats["missing_points"] == 0


def test_replay_refuses_changed_manifest_before_loading_scene(tmp_path: Path) -> None:
    manifest = tmp_path / "evaluation.json"
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        read_manifest(tmp_path / "missing", manifest)
