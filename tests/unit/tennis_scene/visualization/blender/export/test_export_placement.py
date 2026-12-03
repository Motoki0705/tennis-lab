"""Placement bundle exporter: shapes, NaN semantics and rejection paths."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.submodules.configuration import SmplAssetPaths
from src.tasks.base.data import ReferenceViewSelection, StableCameraIdTable
from src.tasks.base.generate_dataset import (
    build_court_view_record,
    resolve_court_keypoint_contract,
)
from src.tennis_scene.motion_alignment.mesh_placement import (
    canonicalize_incam_body,
    interpolate_rotations,
)
from src.tennis_scene.motion_alignment.temporal import TemporalPlacementConfig
from src.tennis_scene.pipeline.components.body.body_placement import BodyPlacementOutput
from src.tennis_scene.pipeline.components.body.body_view_selection import (
    BodySelection,
    BodyViewSelectionOutput,
)
from src.tennis_scene.pipeline.components.body.gvhmr import (
    GVHMRModule,
    GVHMROutput,
    RecoveredBody,
    RecoveredBodySegment,
)
from src.tennis_scene.pipeline.components.body.hmr2_features import (
    HMR2BodyFeatures,
    HMR2FeatureSegment,
    HMR2FeaturesOutput,
)
from src.tennis_scene.pipeline.components.body.reconstruction import (
    reconstruct_player_bodies,
    trace_player_placement,
)
from src.tennis_scene.pipeline.components.body.types import (
    BodyGeometry,
    BodyParameters,
    BodyRecoveryRequest,
)
from src.tennis_scene.pipeline.components.court.camera_alignment import (
    CameraAlignmentOutput,
)
from src.tennis_scene.pipeline.components.court.camera_geometry import (
    CalibrationSet,
    CameraGeometryResult,
    LocalCourtCalibration,
)
from src.tennis_scene.pipeline.components.court.court_calibration import (
    CourtCalibrationOutput,
)
from src.tennis_scene.pipeline.components.court.court_kp import CourtKPResult
from src.tennis_scene.pipeline.components.people.identity import PlayerIdentitiesOutput
from src.tennis_scene.pipeline.components.people.pose_estimation import (
    PoseEstimationModule,
)
from src.tennis_scene.pipeline.components.people.triangulation import (
    PlayerSkeleton,
    PlayerTriangulationOutput,
)
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.tennis_scene.pipeline.observation_types import (
    GroupedObservations,
    ObjectObservations,
)
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.visualization.blender.export.placement import (
    PLACEMENT_BUNDLE_SCHEMA,
    PLACEMENT_SENSOR_WIDTH_MM,
    PLACEMENT_TOLERANCE_M,
    PlacementExportConfig,
    PlacementInputs,
    _assert_world_matches,
    _asset_binding,
    _placement_config,
    _read_artifact,
    export_placement_bundle,
    read_placement_inputs,
)
from src.tennis_scene.visualization.blender.export.placement_ranking import (
    PlacementRankConfig,
    rank_placement_candidates,
)
from src.tennis_scene.visualization.blender.export.pointcache import read_pc2
from src.utils.checksum import dual_sha256
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import json_value
from src.utils.schema.player import COCO17_SKELETON
from src.utils.video.writer import save_video_rgb

FRAMES = 16
VERTICES = 12
IDENTITY = 7
FPS = 30.0
SIZE = (1280, 720)


@pytest.mark.parametrize('version', [1, PoseEstimationModule.io.version, 99])
def test_placement_reader_accepts_current_and_historical_pose(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: int) -> None:
    from types import SimpleNamespace

    from src.tennis_scene.pipeline.storage.clip_store import ClipStore
    from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
    from src.tennis_scene.visualization.blender.export import placement
    from src.utils.io import json_value
    source = ClipSource('reader', (SourceVideo('cam0', tmp_path / 'missing.mp4', 'media', 2, 30., 64, 48),))
    pose = ObjectObservations(('cam0',), (64, 48), 30., np.full((1, 2, 1, 17, 2), [17, 23], np.float32),
        np.ones((1, 2, 1, 17), np.float32), np.ones((1, 2, 1), bool), np.array([[42]], np.int64))
    store = ClipStore(tmp_path / 'store', json_value(source))
    store.publish('pose_estimation/cam0', pose, ArtifactCodec(ObjectObservations), schema='person_poses', version=version,
                  identity={}, dependencies={}, provenance={'origin': 'import'})
    original = placement._read_artifact
    def read(reader: Any, node: str, **kwargs: Any) -> Any:
        if node.startswith('pose_estimation/'):
            return original(reader, node, **kwargs)
        # Other artifact families are outside this pose-reader contract. Stop
        # at assembly, after the real public reader and typed pose codec ran.
        return SimpleNamespace(geometry=object(), skeleton=object(), players=object()), {}
    def assembled(self: Any, context: Any, artifacts: Any) -> Any:
        np.testing.assert_array_equal(artifacts['pose_cam0'].uv_px[0, 1, 0, 0], [17, 23])
        assert artifacts['pose_cam0'].local_track_ids.tolist() == [[42]]
        raise RuntimeError('pose adoption completed')
    monkeypatch.setattr(placement, '_read_artifact', read)
    monkeypatch.setattr(placement.BodyPlacementInputAssembler, 'assemble', assembled)
    if version == 99:
        with pytest.raises(ValueError, match='requires person_poses'):
            placement.read_placement_inputs(store.root, human_vis_threshold=.3)
    else:
        with pytest.raises(RuntimeError, match='pose adoption completed'):
            placement.read_placement_inputs(store.root, human_vis_threshold=.3)


class _FakeGeometry:
    """Deterministic CPU stand-in for the SMPL vertex/COCO17 reconstructors."""

    def __init__(self) -> None:
        rng = np.random.default_rng(20261017)
        self._root: NDArray[np.float64] = np.zeros(VERTICES, np.float64)
        self._root[0] = 1.0
        self._base_vertices = rng.normal(0.12, size=(VERTICES, 3)).astype(np.float32)
        self._base_vertices[0] = np.array([0.05, -0.02, 1.15], np.float32)
        self._base_joints = np.array(
            [
                [0.00, 0.00, 1.75],
                [-0.05, 0.02, 1.78],
                [0.05, 0.02, 1.78],
                [-0.10, 0.01, 1.75],
                [0.10, 0.01, 1.75],
                [-0.20, 0.00, 1.50],
                [0.20, 0.00, 1.50],
                [-0.28, 0.02, 1.25],
                [0.28, 0.02, 1.25],
                [-0.34, 0.04, 1.00],
                [0.34, 0.04, 1.00],
                [-0.12, 0.00, 1.00],
                [0.12, 0.00, 1.00],
                [-0.13, 0.00, 0.55],
                [0.13, 0.00, 0.55],
                [-0.14, 0.00, 0.10],
                [0.14, 0.00, 0.10],
            ],
            np.float32,
        )
        self._vertex_pattern = rng.normal(0.08, size=(VERTICES, 3)).astype(np.float32)
        self._vertex_pattern[0] = 0.0
        self._joint_pattern = rng.normal(0.12, size=(17, 3)).astype(np.float32)
        self._joint_pattern -= self._joint_pattern[[11, 12]].mean(0)
        self.unloaded = False

    @property
    def root_regressor(self) -> NDArray[np.float64]:
        return self._root

    def reconstruct(self, parameters: BodyParameters) -> BodyGeometry:
        pose = parameters.body_pose[:, :3]
        vertices = (
            self._base_vertices[None]
            + parameters.transl[:, None, :]
            + pose[:, None, :] * self._vertex_pattern[None]
        )
        joints = (
            self._base_joints[None]
            + 0.5 * parameters.transl[:, None, :]
            + pose[:, None, :] * self._joint_pattern[None]
        )
        return BodyGeometry(vertices.astype(np.float32), joints.astype(np.float32))

    def unload(self) -> None:
        self.unloaded = True


def _cameras() -> tuple[PinholeCamera, ...]:
    intrinsic = np.array(
        [[800.0, 0.0, 640.0], [0.0, 800.0, 360.0], [0.0, 0.0, 1.0]]
    )
    first = PinholeCamera("cam0", intrinsic, np.eye(3), np.array([0.0, 0.0, 8.0]))
    second = PinholeCamera(
        "cam1",
        intrinsic,
        Rotation.from_euler("y", 0.4).as_matrix(),
        np.array([0.5, 0.0, 8.0]),
    )
    return first, second


def _segments(adjacent: bool = False, *, tilt_body: bool = False) -> tuple[RecoveredBodySegment, ...]:
    body_pose: NDArray[np.float32] = np.zeros((FRAMES, 63), np.float32)
    body_pose[:, 0] = np.linspace(-0.25, 0.25, FRAMES, dtype=np.float32)
    orient: NDArray[np.float32] = np.zeros((FRAMES, 3), np.float32)
    orient[:, 2] = np.linspace(-0.35, 0.40, FRAMES, dtype=np.float32)
    if tilt_body:
        orient[:] = (Rotation.from_rotvec(orient) * Rotation.from_euler("x", 0.5)).as_rotvec()
    betas: NDArray[np.float32] = np.zeros((FRAMES, 10), np.float32)
    betas[:, 0] = 0.3
    transl: NDArray[np.float32] = np.zeros((FRAMES, 3), np.float32)
    transl[:, 0] = 0.20 * np.sin(np.arange(FRAMES) * 0.7)
    transl[:, 1] = -0.15 * np.cos(np.arange(FRAMES) * 0.5)
    transl[:, 2] = 0.04 * np.arange(FRAMES)
    sources: tuple[NDArray[np.int64], ...]
    if adjacent:
        sources = (
            np.arange(0, 8, dtype=np.int64),
            np.arange(8, 16, dtype=np.int64),
        )
    else:
        sources = (
            np.arange(0, 6, dtype=np.int64),
            np.arange(8, 14, dtype=np.int64),
        )
    return tuple(
        RecoveredBodySegment(
            source,
            BodyParameters(
                body_pose=body_pose[source],
                global_orient=orient[source],
                betas=betas[source],
                transl=transl[source],
            ),
            len(source),
        )
        for source in sources
    )


def _valid_mask() -> NDArray[np.bool_]:
    valid: NDArray[np.bool_] = np.zeros((FRAMES, 17), bool)
    valid[0:3] = True
    valid[3, :3] = True
    valid[4:6] = True
    valid[8:10] = True
    valid[10, :3] = True
    valid[11:14] = True
    return valid


@dataclass(frozen=True)
class _Case:
    inputs: PlacementInputs
    config: PlacementExportConfig
    geometry: _FakeGeometry
    faces_path: Path
    video_path: Path
    skeleton: PlayerSkeleton
    grouped: GroupedObservations
    trace_valid: NDArray[np.bool_]
    trace_frames: NDArray[np.int64]


def _dense_parameters(
    params: BodyParameters, source: NDArray[np.int64], selected: NDArray[np.int64]
) -> BodyParameters:
    return BodyParameters(
        interpolate_rotations(params.body_pose, source, selected),
        interpolate_rotations(params.global_orient, source, selected),
        np.repeat(params.betas[:1], len(selected), axis=0),
        np.stack(
            [np.interp(selected, source, params.transl[:, column]) for column in range(3)],
            -1,
        ).astype(np.float32),
    )


def _build_case(
    tmp_path: Path, *, adjacent: bool = False, t0: int = 2,
    cameras: tuple[PinholeCamera, ...] | None = None, refit: bool = False,
) -> _Case:
    geometry = _FakeGeometry()
    cameras = _cameras() if cameras is None else cameras
    segments = _segments(adjacent, tilt_body=refit)
    valid = _valid_mask()
    canonical_frames: NDArray[np.float64] = np.zeros((FRAMES, 17, 3), np.float64)
    for segment in segments:
        source = segment.source_frames
        dense: NDArray[np.int64] = np.arange(
            int(source[0]), int(source[-1]) + 1, dtype=np.int64
        )
        params = _dense_parameters(segment.parameters, source, dense)
        body = geometry.reconstruct(params)
        canonical = canonicalize_incam_body(
            body.vertices, body.coco17, params.global_orient, cameras[0], geometry.root_regressor
        )
        canonical_frames[source] = canonical.joints
    true_scale = 1.12
    target: NDArray[np.float32] = np.zeros((FRAMES, 17, 3), np.float32)
    for frame in range(8):
        angle = 0.35 + 0.06 * frame
        root = np.array([1.2 + 0.05 * frame, -1.5 + 0.08 * frame, 0.8])
        correction = Rotation.from_euler("z", angle).as_matrix()
        target[frame] = true_scale * (correction @ canonical_frames[frame].T).T + root
    target[8:14] = np.array([2.0, -0.5, 1.0], np.float32)
    target[~valid] = 0

    uv: NDArray[np.float32] = np.zeros((1, 2, FRAMES, 17, 2), np.float32)
    for camera_index, camera in enumerate(cameras):
        projected, front = camera.project(target.astype(np.float64))
        assert front[valid].all()
        uv[0, camera_index, valid] = projected[valid].astype(np.float32)
    confidence = np.broadcast_to(
        np.where(valid, 0.9, 0.0)[None, None], (1, 2, FRAMES, 17)
    ).copy()
    inliers = np.broadcast_to(valid[None, None], (1, 2, FRAMES, 17)).copy()
    skeleton = PlayerSkeleton(
        target[None].copy(),
        valid[None].copy(),
        np.zeros((1, FRAMES, 17), np.uint8),
        inliers,
        np.where(inliers, 2.0, 0.0).astype(np.float32),
    )
    grouped = GroupedObservations(
        np.array([IDENTITY], np.int64),
        uv,
        confidence,
        np.broadcast_to(valid[None, None], (1, 2, FRAMES, 17)).copy(),
        np.zeros((1, 2, FRAMES), np.int64),
    )
    raw = ObjectObservations(
        ("cam0", "cam1"),
        SIZE,
        FPS,
        np.zeros((2, FRAMES, 1, 17, 2), np.float32),
        np.zeros((2, FRAMES, 1, 17), np.float32),
        np.ones((2, FRAMES, 1), bool),
        np.zeros((2, 1), np.int64),
        np.zeros((2, FRAMES, 1, 3), np.float32),
    )
    recovered = GVHMROutput((RecoveredBody(IDENTITY, "cam0", segments),))
    config = TemporalPlacementConfig()
    if refit:
        config = replace(
            config,
            gvhmr_flip_refit_seed_deg=15,
            gvhmr_flip_refit_grow_deg=15,
            gvhmr_flip_refit_max_deg=15,
            gvhmr_flip_refit_sigma_deg=4,
        )
    reprojection_px = 20.0 if refit else 1e9
    placed = reconstruct_player_bodies(
        grouped,
        raw,
        skeleton,
        cameras,
        recovered,
        body=geometry,
        reprojection_px=reprojection_px,
        placement_config=config,
    )
    geometry.unloaded = False
    trace = trace_player_placement(
        recovered.bodies[0],
        skeleton,
        grouped,
        cameras,
        player=0,
        body=geometry,
        fps=FPS,
        reprojection_px=reprojection_px,
        placement_config=config,
    )

    video_path = tmp_path / "cam0.mp4"
    save_video_rgb(np.zeros((FRAMES, 720, 1280, 3), np.uint8), video_path, fps=FPS)
    source = ClipSource(
        "synthetic",
        (
            SourceVideo("cam0", video_path, dual_sha256(video_path), FRAMES, FPS, *SIZE),
            SourceVideo(
                "cam1", tmp_path / "cam1.mp4", "0" * 64, FRAMES, FPS, *SIZE
            ),
        ),
    )
    joint_regressor: NDArray[np.float32] = np.zeros((1, VERTICES), np.float32)
    joint_regressor[0, 0] = 1.0
    assets = SmplAssetPaths(
        hmr2_mean_params=tmp_path / "hmr2_mean_params.npz",
        smplx_to_smpl=tmp_path / "smplx_to_smpl.pt",
        smpl_coco17_regressor=tmp_path / "smpl_coco17.pt",
        smplx_verts437=tmp_path / "smplx_verts437.pt",
        smpl_neutral_joint_regressor=tmp_path / "joint_regressor.pt",
    )
    faces_path = tmp_path / "faces.npz"
    np.savez(faces_path, f=np.array([[0, 1, 2], [1, 2, 3]], np.int64))
    inputs = PlacementInputs(
        source=source,
        cameras=cameras,
        grouped=grouped,
        skeleton=skeleton,
        recovered=recovered,
        placed=placed,
        placement_config=config,
        reprojection_px=reprojection_px,
        joint_regressor=joint_regressor,
        body_assets=assets,
        body_models_dir=tmp_path / "body_models",
        asset_provenance={},
        artifact_provenance={},
        store_provenance={},
    )
    export_config = PlacementExportConfig(
        identity=IDENTITY,
        frames=(0, 6),
        t0=t0,
        plate_camera_id="cam0",
        plate_video_path=video_path,
        human_vis_threshold=0.15,
    )
    return _Case(
        inputs,
        export_config,
        geometry,
        faces_path,
        video_path,
        skeleton,
        grouped,
        np.asarray(trace.valid),
        np.asarray(trace.frames),
    )


def _export(case: _Case, output_dir: Path) -> Path:
    exported: Path = export_placement_bundle(
        case.inputs,
        body=case.geometry,
        output_dir=output_dir,
        config=case.config,
        smpl_faces_path=case.faces_path,
        resolved_config={"mode": "export", "identity": IDENTITY},
        git_commit="a" * 40,
    )
    return exported


def test_export_writes_schema_shapes_and_nan(tmp_path: Path) -> None:
    case = _build_case(tmp_path)
    output = tmp_path / "bundle"
    manifest_path = _export(case, output)

    import json

    manifest = json.loads(manifest_path.read_text())
    assert manifest["schema"] == PLACEMENT_BUNDLE_SCHEMA
    assert manifest["fps"] == FPS
    assert manifest["frames"]["start"] == 0
    assert manifest["frames"]["stop"] == 6
    assert manifest["t0"] == 2
    assert manifest["identity"] == IDENTITY
    assert manifest["gvhmr_camera_id"] == "cam0"
    assert manifest["scale"] > 0
    assert manifest["coco17_skeleton"] == [list(edge) for edge in COCO17_SKELETON]
    assert set(manifest["court"]) == {"ground_lines", "runoff_xy", "net"}
    assert manifest["provenance"]["data_origin"] == "measured"
    assert manifest["provenance"]["git_commit"] == "a" * 40
    assert manifest["provenance"]["resolved_config"]["mode"] == "export"
    assert manifest["plate"]["camera_id"] == "cam0"
    assert manifest["plate"]["video_sha256"] == dual_sha256(case.video_path)

    body = read_pc2(output / "body_local.pc2")[0]
    assert body.shape == (6, VERTICES, 3)
    assert body.dtype == np.float32
    valid = np.load(output / "valid.npy")
    assert valid.shape == (6,)
    assert valid.dtype == np.bool_
    assert not valid.all()
    assert np.isfinite(body).all()
    np.testing.assert_array_equal(body[~valid], 0.0)

    joints = np.load(output / "joints_local.npy")
    assert joints.shape == (6, 17, 3)
    assert joints.dtype == np.float64
    target = np.load(output / "target_joints.npy")
    assert target.shape == (6, 17, 3)
    assert target.dtype == np.float32
    weights = np.load(output / "target_weights.npy")
    assert weights.shape == (6, 17)
    assert weights.dtype == np.float64
    hip = np.load(output / "hip_position.npy")
    assert hip.shape == (6, 3)
    assert hip.dtype == np.float64
    yaw = np.load(output / "yaw_correction.npy")
    assert yaw.shape == (6,)
    assert yaw.dtype == np.float64
    t0_vertices = np.load(output / "placed_vertices_t0.npy")
    assert t0_vertices.shape == (VERTICES, 3)
    assert t0_vertices.dtype == np.float32
    faces = np.load(output / "smpl_faces.npy")
    assert faces.shape == (2, 3)
    assert faces.dtype == np.int32
    assert sorted(path.name for path in (output / "plate").iterdir()) == [
        f"{frame:05d}.jpg" for frame in range(6)
    ]

    # target_joints keeps NaN for invalid triangulation joints and never a
    # fabricated coordinate; target_weights is zero there.
    expected_valid = case.skeleton.valid[0, case.trace_frames[:6]]
    assert np.isnan(target[~expected_valid]).all()
    assert (weights[~expected_valid] == 0).all()
    assert np.isfinite(target[expected_valid]).all()


def test_export_manifest_records_plate_camera_calibration(tmp_path: Path) -> None:
    case = _build_case(tmp_path)

    import json

    manifest = json.loads(_export(case, tmp_path / "bundle").read_text())
    camera = case.inputs.cameras[0]
    assert manifest["width"] == SIZE[0]
    assert manifest["height"] == SIZE[1]
    assert manifest["plate"]["camera_id"] == "cam0"
    np.testing.assert_array_equal(
        manifest["camera"]["opencv"]["K"], camera.intrinsic
    )
    np.testing.assert_array_equal(
        manifest["camera"]["opencv"]["R"], camera.rotation
    )
    np.testing.assert_array_equal(
        manifest["camera"]["opencv"]["t"], camera.translation
    )
    blender = manifest["camera"]["blender"]
    assert blender["resolution_x"] == SIZE[0]
    assert blender["resolution_y"] == SIZE[1]
    assert blender["sensor_fit"] == "HORIZONTAL"
    assert blender["sensor_width_mm"] == PLACEMENT_SENSOR_WIDTH_MM
    assert blender["lens_mm"] == pytest.approx(
        camera.intrinsic[0, 0] * PLACEMENT_SENSOR_WIDTH_MM / SIZE[0]
    )
    np.testing.assert_allclose(
        blender["location"], -camera.rotation.T @ camera.translation
    )


def test_export_uses_the_selected_plate_camera(tmp_path: Path) -> None:
    case = _build_case(tmp_path)
    cam1_video = tmp_path / "cam1.mp4"
    frames: NDArray[np.uint8] = np.ones((FRAMES, 720, 1280, 3), np.uint8)
    save_video_rgb(frames, cam1_video, fps=FPS)
    source = case.inputs.source
    videos = (
        source.videos[0],
        SourceVideo(
            "cam1",
            cam1_video,
            dual_sha256(cam1_video),
            FRAMES,
            FPS,
            *SIZE,
        ),
    )
    inputs = replace(
        case.inputs,
        source=ClipSource(source.clip_id, videos),
    )
    config = replace(case.config, plate_camera_id="cam1", plate_video_path=cam1_video)

    import json

    manifest = json.loads(
        export_placement_bundle(
            inputs,
            body=case.geometry,
            output_dir=tmp_path / "bundle",
            config=config,
            smpl_faces_path=case.faces_path,
        ).read_text()
    )
    selected = inputs.cameras[1]
    np.testing.assert_array_equal(
        manifest["camera"]["opencv"]["K"], selected.intrinsic
    )
    np.testing.assert_array_equal(
        manifest["camera"]["opencv"]["R"], selected.rotation
    )
    assert manifest["plate"]["camera_id"] == "cam1"


def test_export_rejects_uncalibrated_plate_camera(tmp_path: Path) -> None:
    case = _build_case(tmp_path)
    # cam2 is a source camera but the fixture has no calibration for it.
    source = case.inputs.source
    cam2_video = tmp_path / "cam2.mp4"
    videos = source.videos + (
        SourceVideo("cam2", cam2_video, "0" * 64, FRAMES, FPS, *SIZE),
    )
    inputs = replace(case.inputs, source=ClipSource(source.clip_id, videos))
    config = replace(case.config, plate_camera_id="cam2")
    with pytest.raises(ValueError, match="has no calibrated camera"):
        export_placement_bundle(
            inputs,
            body=case.geometry,
            output_dir=tmp_path / "bundle",
            config=config,
            smpl_faces_path=case.faces_path,
        )
    assert not (tmp_path / "bundle").exists()


def test_export_accepts_a_window_that_starts_later(tmp_path: Path) -> None:
    case = _build_case(tmp_path)
    config = replace(case.config, frames=(2, 6), t0=4)
    manifest_path = export_placement_bundle(
        case.inputs,
        body=case.geometry,
        output_dir=tmp_path / "bundle",
        config=config,
        smpl_faces_path=case.faces_path,
    )

    import json

    manifest = json.loads(manifest_path.read_text())
    assert manifest["frames"]["source_frames"] == [2, 3, 4, 5]
    assert manifest["t0"] == 4
    assert np.load(tmp_path / "bundle" / "valid.npy").shape == (4,)
    assert np.load(tmp_path / "bundle" / "placed_vertices_t0.npy").shape == (
        VERTICES,
        3,
    )


def test_export_rejects_existing_output(tmp_path: Path) -> None:
    case = _build_case(tmp_path)
    output = tmp_path / "bundle"
    output.mkdir()
    with pytest.raises(FileExistsError):
        _export(case, output)


def test_export_rejects_invalid_t0(tmp_path: Path) -> None:
    # Frame 3 is in the first GVHMR segment but rejected for insufficient joints.
    case = _build_case(tmp_path, t0=3)
    with pytest.raises(ValueError, match="t0=3 is not valid"):
        _export(case, tmp_path / "bundle")


def test_export_rejects_frames_that_cross_segments(tmp_path: Path) -> None:
    case = _build_case(tmp_path, adjacent=True)
    config = replace(case.config, frames=(4, 12), t0=4)
    with pytest.raises(ValueError, match="cross GVHMR segments"):
        export_placement_bundle(
            case.inputs,
            body=case.geometry,
            output_dir=tmp_path / "bundle",
            config=config,
            smpl_faces_path=case.faces_path,
        )


def test_export_rejects_frames_outside_recovered_segment(tmp_path: Path) -> None:
    case = _build_case(tmp_path)
    config = replace(case.config, frames=(4, 10), t0=4)
    with pytest.raises(ValueError, match="missing source frames"):
        export_placement_bundle(
            case.inputs,
            body=case.geometry,
            output_dir=tmp_path / "bundle",
            config=config,
            smpl_faces_path=case.faces_path,
        )


def test_export_rejects_a_saved_placement_that_disagrees(tmp_path: Path) -> None:
    case = _build_case(tmp_path)
    placed = case.inputs.placed
    assert placed.vertices_local is not None
    placed.vertices_local[0, 2, 0] += 1.0
    with pytest.raises(ValueError, match="differs from the saved body_placement"):
        _export(case, tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()


def test_export_rejects_non_finite_saved_placement(tmp_path: Path) -> None:
    case = _build_case(tmp_path)
    placed = case.inputs.placed
    assert placed.vertices_local is not None
    placed.vertices_local[0, 2, 0, 0] = np.nan
    with pytest.raises(ValueError, match="saved world position is non-finite") as error:
        _export(case, tmp_path / "bundle")
    message = str(error.value)
    assert "identity=7" in message
    assert "source_frame=2" in message
    assert "vertex=" in message
    assert not (tmp_path / "bundle").exists()


def test_assert_world_matches_rejects_non_finite_recomputed() -> None:
    recomputed: NDArray[np.float64] = np.zeros((1, 2, 3), np.float64)
    saved: NDArray[np.float64] = np.zeros((1, 2, 3), np.float64)
    recomputed[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="recomputed world position is non-finite"):
        _assert_world_matches(
            recomputed,
            saved,
            np.ones(1, bool),
            np.asarray([5], np.int64),
            IDENTITY,
            context="Recomputed placement",
        )


def test_assert_world_matches_tolerance_is_inclusive() -> None:
    recomputed: NDArray[np.float64] = np.zeros((1, 2, 3), np.float64)
    saved: NDArray[np.float64] = np.zeros((1, 2, 3), np.float64)
    mask: NDArray[np.bool_] = np.ones(1, bool)
    frames = np.asarray([3], np.int64)
    saved[0, 0, 0] = PLACEMENT_TOLERANCE_M
    with pytest.raises(ValueError, match="by at least"):
        _assert_world_matches(
            recomputed, saved, mask, frames, IDENTITY, context="Recomputed placement"
        )
    saved[0, 0, 0] = np.nextafter(PLACEMENT_TOLERANCE_M, 0.0)
    _assert_world_matches(
        recomputed, saved, mask, frames, IDENTITY, context="Recomputed placement"
    )


def test_export_rejects_root_validity_mismatch(tmp_path: Path) -> None:
    case = _build_case(tmp_path)
    case.inputs.placed.root_valid[0, 1] = False
    with pytest.raises(ValueError, match="root_valid disagrees") as error:
        _export(case, tmp_path / "bundle")
    message = str(error.value)
    assert "identity=7" in message
    assert "source_frames=[1]" in message
    assert "saved_root_valid=[False]" in message
    assert "trace_valid=[True]" in message
    assert not (tmp_path / "bundle").exists()


def test_export_rejects_missing_saved_body_at_t0(tmp_path: Path) -> None:
    case = _build_case(tmp_path)
    case.inputs.placed.smpl_valid[0, 2] = False
    with pytest.raises(ValueError, match="has no saved SMPL body"):
        _export(case, tmp_path / "bundle")


def test_export_rejects_plate_video_hash_mismatch(tmp_path: Path) -> None:
    case = _build_case(tmp_path)
    other = tmp_path / "other.mp4"
    frames: NDArray[np.uint8] = np.zeros((FRAMES, 720, 1280, 3), np.uint8)
    frames[..., 0] = 7
    save_video_rgb(frames, other, fps=FPS)
    config = replace(case.config, plate_video_path=other)
    with pytest.raises(ValueError, match="Plate video SHA-256 mismatch"):
        export_placement_bundle(
            case.inputs,
            body=case.geometry,
            output_dir=tmp_path / "bundle",
            config=config,
            smpl_faces_path=case.faces_path,
        )


def test_target_joints_nan_comes_from_trace_not_zeros(tmp_path: Path) -> None:
    case = _build_case(tmp_path)
    trace = trace_player_placement(
        case.inputs.recovered.bodies[0],
        case.skeleton,
        case.grouped,
        case.inputs.cameras,
        player=0,
        body=case.geometry,
        fps=FPS,
        reprojection_px=case.inputs.reprojection_px,
        placement_config=case.inputs.placement_config,
    )
    invalid = ~case.skeleton.valid[0, trace.frames]
    assert np.isnan(trace.target_joints[invalid]).all()


def _publish_placement_store(case: _Case, root: Path, *, body_version: int) -> ClipStore:
    """Persist typed production outputs, with the current feature ancestry."""
    inputs = case.inputs
    store = ClipStore(root, json_value(inputs.source), memory_entries=0)
    refs: dict[str, ArtifactRef] = {}

    def publish(node: str, schema: str, value: Any, *, version: int = 1,
                dependencies: Mapping[str, ArtifactRef] | None = None,
                settings: Mapping[str, Any] | None = None) -> None:
        refs[node] = store.publish(node, value, ArtifactCodec(type(value)), schema=schema, version=version,
            identity={'settings': settings or {}}, dependencies=dependencies or {}, provenance={'origin': 'component'})

    contract = resolve_court_keypoint_contract('camera_view_v2')
    selection = ReferenceViewSelection.create(
        stable_camera_id_table=StableCameraIdTable.from_complete_scene_camera_ids(inputs.source.camera_ids),
        selected_views=tuple(build_court_view_record(camera_id=c.camera_id,
            camera_center_court_m=c.center.tolist(), contract=contract) for c in inputs.cameras), reference_camera_id='cam0')
    calibration = CalibrationSet(tuple(LocalCourtCalibration(camera, index, 0, np.eye(3), 0.0)
        for index, camera in enumerate(inputs.cameras)), {})
    courts = CourtKPResult(np.zeros((2, FRAMES, 14, 2), np.float32), np.ones((2, FRAMES, 14), np.float32),
        np.arange(FRAMES, dtype=np.int32))
    publish('court_calibration', 'local_court_calibration', CourtCalibrationOutput(courts, calibration, 'cam0', {}))
    publish('camera_alignment', 'aligned_cameras', CameraAlignmentOutput(CameraGeometryResult(
        inputs.source.camera_ids, 'cam0', (False, False), inputs.cameras, selection, {})),
        dependencies={'calibration': refs['court_calibration']})
    publish('player_association', 'person_identities', PlayerIdentitiesOutput(inputs.source.camera_ids,
        np.zeros((2, 1), np.int64), np.full((2, 1, FRAMES), IDENTITY, np.int64), {}), version=3)
    for index, camera_id in enumerate(inputs.source.camera_ids):
        pose = ObjectObservations((camera_id,), SIZE, FPS, inputs.grouped.uv_px[:, index].transpose(1, 0, 2, 3)[None],
            inputs.grouped.confidence[:, index].transpose(1, 0, 2)[None].astype(np.float32), np.ones((1, FRAMES, 1), bool),
            np.zeros((1, 1), np.int64), np.full((1, FRAMES, 1, 3), 20, np.float32))
        publish(f'pose_estimation/{camera_id}', 'person_poses', pose)
    publish('player_triangulation', 'player_skeletons', PlayerTriangulationOutput(inputs.skeleton),
        dependencies={'alignment': refs['camera_alignment']},
        settings={'reprojection_px': inputs.reprojection_px / inputs.source.pixel_threshold_scale})
    segments = inputs.recovered.bodies[0].segments
    video = inputs.source.video('cam0')
    requests = tuple(BodyRecoveryRequest(video.path, segment.source_frames,
        np.full((len(segment.source_frames), 17, 3), 0.8, np.float32),
        np.full((len(segment.source_frames), 3), 20, np.float32), SIZE, inputs.cameras[0].intrinsic) for segment in segments)
    publish('body_view_selection', 'body_view_selection', BodyViewSelectionOutput((BodySelection(
        IDENTITY, 'cam0', requests, tuple(len(s.source_frames) for s in segments)),)))
    publish('hmr2_features', 'hmr2_features', HMR2FeaturesOutput(inputs.source.clip_id, (HMR2BodyFeatures(
        IDENTITY, 'cam0', video.sha256, tuple(HMR2FeatureSegment(i, s.source_frames,
            np.zeros((len(s.source_frames), 1024), np.float32)) for i, s in enumerate(segments))),)),
        dependencies={'selection': refs['body_view_selection']})
    publish('gvhmr', GVHMRModule.io.output_schema, inputs.recovered, version=body_version,
        dependencies={'selection': refs['body_view_selection'], **({'features': refs['hmr2_features']} if body_version >= 2 else {})})
    assets = {'body_model': inputs.body_models_dir / 'smplx' / 'SMPLX_NEUTRAL.npz',
        **{f'smpl_{key}': value for key, value in asdict(inputs.body_assets).items()}}
    for path in assets.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'fake asset, read only through the injected CPU geometry')
    # The saved config precedes the production pixel-threshold scaling.
    scale = inputs.source.pixel_threshold_scale
    config = replace(inputs.placement_config,
        max_reprojection_rms_px=inputs.placement_config.max_reprojection_rms_px / scale,
        reprojection_weight_sigma_px=inputs.placement_config.reprojection_weight_sigma_px / scale)
    publish('body_placement', 'placed_bodies', BodyPlacementOutput(inputs.placed),
        dependencies={'recovered': refs['gvhmr']}, settings={'config': json_value(config),
            'assets': {name: {'path': str(path), 'sha256': dual_sha256(path)} for name, path in assets.items()}})
    return store


def test_placement_export_requires_the_recorded_solver_budget(tmp_path: Path) -> None:
    source = ClipSource(
        "reader",
        (SourceVideo("cam0", tmp_path / "missing.mp4", "media", 2, FPS, *SIZE),),
    )
    config = asdict(TemporalPlacementConfig(max_nfev=200))
    descriptor = {"identity": {"settings": {"config": config}}}
    assert _placement_config(descriptor, source).max_nfev == 200

    del config["max_nfev"]
    with pytest.raises(ValueError, match="max_nfev"):
        _placement_config(descriptor, source)


@pytest.mark.parametrize('body_version', [1, GVHMRModule.io.version, 3], ids=['historical-v1', 'current-v2', 'unsupported-v3'])
def test_saved_body_versions_feed_placement_export_and_ranking(tmp_path: Path, body_version: int) -> None:
    import json

    # The saved court-view contract rejects cameras on the court mid-plane.
    cameras = tuple(replace(c, translation=c.translation + np.array([0.0, 1.0, 0.0])) for c in _cameras())
    case = _build_case(tmp_path, cameras=cameras)
    store = _publish_placement_store(case, tmp_path / 'store', body_version=body_version)
    if body_version == 3:
        with pytest.raises(ValueError, match='requires body_parameters'):
            read_placement_inputs(store.root, human_vis_threshold=0.15, joint_regressor=case.inputs.joint_regressor)
        return
    restored = read_placement_inputs(store.root, human_vis_threshold=0.15, joint_regressor=case.inputs.joint_regressor)
    assert restored.artifact_provenance['gvhmr']['version'] == body_version
    np.testing.assert_array_equal(restored.recovered.bodies[0].segments[1].parameters.transl,
        case.inputs.recovered.bodies[0].segments[1].parameters.transl)
    manifest = export_placement_bundle(restored, body=case.geometry, output_dir=tmp_path / 'bundle',
        config=case.config, smpl_faces_path=case.faces_path, git_commit='test')
    assert json.loads(manifest.read_text())['provenance']['artifacts']['gvhmr']['version'] == body_version
    ranking = rank_placement_candidates(restored, body=case.geometry, config=PlacementRankConfig(min_valid_ratio=0.5),
        plate_camera_id='cam0', plate_video_path=case.video_path, output_path=tmp_path / 'ranking.json', git_commit='test')
    result = json.loads(ranking.read_text())
    assert result['candidates'] and result['artifacts']['gvhmr']['version'] == body_version


@pytest.mark.parametrize("mode", ["export", "rank"])
def test_saved_refit_mesh_feeds_placement_export_and_ranking(tmp_path: Path, mode: str) -> None:
    import json

    cameras = tuple(
        replace(camera, translation=camera.translation + np.array([0.0, 1.0, 0.0]))
        for camera in _cameras()
    )
    case = _build_case(tmp_path, cameras=cameras, refit=True)
    refits = case.inputs.placed.diagnostics["players"][str(IDENTITY)]["gvhmr_flip_refits"]
    assert any(
        interval["status"] == "replaced"
        and interval["start_frame"] <= case.config.t0 < interval["end_frame"]
        for interval in refits
    )
    store = _publish_placement_store(case, tmp_path / "store", body_version=GVHMRModule.io.version)
    restored = read_placement_inputs(
        store.root, human_vis_threshold=0.15, joint_regressor=case.inputs.joint_regressor
    )
    assert restored.reprojection_px == 20.0
    if mode == "export":
        manifest = _export(replace(case, inputs=restored), tmp_path / "bundle")
        assert json.loads(manifest.read_text())["t0"] == case.config.t0
    else:
        ranking = rank_placement_candidates(
            restored, body=case.geometry, config=PlacementRankConfig(min_valid_ratio=0.5),
            plate_camera_id="cam0", plate_video_path=case.video_path,
            output_path=tmp_path / "ranking.json", git_commit="test",
        )
        result = json.loads(ranking.read_text())
        assert result["candidates"]
        assert result["verification"][str(IDENTITY)]["max_abs_difference_m"] < PLACEMENT_TOLERANCE_M


class _StubReader:
    def __init__(self, references: Mapping[str, Mapping[str, Any]]) -> None:
        self.root = Path("/nonexistent")
        self.index_path = Path("/nonexistent/scene.json")
        self.source: Mapping[str, Any] = {"clip_id": "x", "videos": []}
        self.source_sha256 = "0" * 64
        self.camera_ids: tuple[str, ...] = ()
        self.references: Mapping[str, Mapping[str, Any]] = references
        self.stale: tuple[str, ...] = ()

    def payload(self, node: str) -> tuple[dict[str, Any], dict[str, Any]]:
        return {}, {"arrays": {}}

    def stale_dependencies(self, node: str) -> tuple[str, ...]:
        return self.stale


def test_read_artifact_rejects_old_person_identities_version() -> None:
    reader = _StubReader(
        {
            "player_association": {
                "artifact_id": "a",
                "path": "x.json",
                "sha256": "b",
                "schema": "person_identities",
                "version": 2,
                "execution_key": "c",
            }
        }
    )
    with pytest.raises(ValueError, match="requires person_identities:3"):
        _read_artifact(
            reader,
            "player_association",
            schema="person_identities",
            version=3,
            output_type=dict,
        )


def test_read_artifact_rejects_superseded_dependencies() -> None:
    reader = _StubReader(
        {
            "body_placement": {
                "artifact_id": "a",
                "path": "x.json",
                "sha256": "b",
                "schema": "placed_bodies",
                "version": 1,
                "execution_key": "c",
            }
        }
    )
    reader.stale = ("alignment: upstream artifact was superseded",)
    with pytest.raises(ValueError, match="superseded dependencies"):
        _read_artifact(
            reader,
            "body_placement",
            schema="placed_bodies",
            version=1,
            output_type=dict,
        )


def test_asset_binding_rejects_sha_mismatch(tmp_path: Path) -> None:
    assets: dict[str, dict[str, str]] = {}
    for key, name in {
        "body_model": "SMPLX_NEUTRAL.npz",
        "smpl_hmr2_mean_params": "smpl_mean_params.npz",
        "smpl_smplx_to_smpl": "smplx2smpl_sparse.pt",
        "smpl_smpl_coco17_regressor": "smpl_coco17_J_regressor.pt",
        "smpl_smplx_verts437": "smplx_verts437.pt",
        "smpl_smpl_neutral_joint_regressor": "smpl_neutral_J_regressor.pt",
    }.items():
        parent = tmp_path / "body_models" / "smplx" if key == "body_model" else tmp_path
        parent.mkdir(parents=True, exist_ok=True)
        path = parent / name
        path.write_bytes(name.encode())
        digest = dual_sha256(path)
        if key == "smpl_smplx_to_smpl":
            digest = "0" * 64
        assets[key] = {"path": str(path), "sha256": digest}
    descriptor = {"identity": {"settings": {"assets": assets, "config": {}}}}
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _asset_binding(descriptor)
