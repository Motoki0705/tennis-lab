"""Headless end-to-end orchestration with known cameras and deterministic predictors."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from numpy.typing import NDArray

from src.tennis_scene.archive import load_scene_result, save_scene_result
from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
from src.tennis_scene.pipeline.components.ball.ball_detection import (
    BallDetectionModule,
    BallDetectionOutput,
)
from src.tennis_scene.pipeline.components.court.court_kp import (
    CourtKPModule,
    CourtKPResult,
)
from src.tennis_scene.pipeline.contracts import ComponentIO
from src.tennis_scene.pipeline.observation_types import ObjectObservations
from src.tennis_scene.pipeline.orchestration.orchestrator import TennisSceneOrchestrator
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.runtime.errors import ReconstructionUnavailable
from src.tennis_scene.pipeline.runtime.inference_runtime import (
    InferenceComponent,
    ModelBorrower,
    ModelSpec,
)
from src.utils.configuration import PathRole
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.schema.court import CourtConfig, court_keypoints_3d
from src.utils.video import VideoInfo


def _camera(name: str, center: list[float]) -> PinholeCamera:
    c = np.asarray(center, np.float64)
    forward = np.array([0., 0., 1.]) - c
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    r = np.stack((right, np.cross(forward, right), forward))
    return PinholeCamera(name, np.array([[900., 0., 640.], [0., 900., 360.], [0., 0., 1.]]), r, -r @ c)


def runtime(tmp_path: Path, *, overrides: tuple[str, ...] = ()) -> PipelineRuntimeConfig:
    config_dir = Path(__file__).parents[4] / "src/tennis_scene/configs"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name="pipeline", overrides=[
            "device=cpu", "gvhmr.enabled=false", f"paths.data_root={tmp_path}",
            f"paths.artifact_root={tmp_path}", f"paths.output_root={tmp_path}",
            f"paths.checkpoint_root={tmp_path / 'ckpt'}", f"paths.external_asset_root={tmp_path / 'third_party'}",
            "output_directory=run", "cache.directory=stages", "event_detection.method=rule",
            *overrides,
        ])
    return PipelineRuntimeConfig.from_config(cfg)


def materialize_assets(paths: Any, tmp_path: Path, *, court: Any = None) -> None:
    """Create stand-ins only for test-owned assets, including SMPL auxiliary files."""
    for path in paths:
        assert path.is_relative_to(tmp_path), f"test asset escapes tmp_path: {path}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"asset")
    if court is not None:
        from tests.unit.tennis_scene.pipeline.config_factories import (
            materialize_court_assets,
        )
        materialize_court_assets(court)
    # Test detectors replace inference, but the declared external implementation
    # must still exist so cache/publication identities exercise the real path.
    from tests.unit.tennis_scene.pipeline.config_factories import (
        materialize_dino_sources,
    )
    materialize_dino_sources(tmp_path / "third_party/DINO")


class FixedStage(InferenceComponent[Any, Any]):
    io: ComponentIO[Any, Any]
    def __init__(self, result: Any) -> None:
        self.result, self.calls = result, 0
    def process(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return self.result

    def model_specs(self) -> dict[str, ModelSpec[Any]]:
        return {}

    def process_with_models(self, inputs: Any, models: ModelBorrower) -> Any:
        return self.process(inputs)
    def cache_identity(self) -> dict[str, Any]:
        from src.tennis_scene.pipeline.provenance.artifacts import document_digest
        from src.utils.io import json_value
        return {'result': document_digest(json_value(self.result))}
    def unload(self) -> None:
        pass


def inputs(*, empty: bool = False, frames: int = 24) -> tuple[CourtKPResult, ObjectObservations, tuple[BallDetectionOutput, ...]]:
    cameras = (_camera("cam0", [-8., -16., 9.]), _camera("cam1", [8., -16., 9.]), _camera("cam2", [5., 16., 9.]))
    local = (cameras[0], cameras[1], cameras[2].half_turned(True))
    template = court_keypoints_3d(CourtConfig(.914, None)).numpy()[:14]
    court_px = np.stack([c.project(template)[0] for c in local])
    kp = np.repeat((court_px / [1279, 719])[:, None], frames, axis=1).astype(np.float32)
    vis = np.repeat(((court_px >= 0) & (court_px < [1280, 720])).all(-1)[:, None], frames, axis=1).astype(np.float32)
    diagnostics: dict[str, Any] = {"output_keypoint_contract": "camera_view_v2", "cameras": []}
    for camera in local:
        h = camera.intrinsic @ np.column_stack((camera.rotation[:, 0], camera.rotation[:, 1], camera.translation))
        diagnostics["cameras"].append({"frames": [{"frame_index": t, "status": "ok", "homography_court_metres_to_image_pixels": h.tolist()} for t in range(frames)]})
    court = CourtKPResult(kp, vis, np.arange(frames, dtype=np.int32), diagnostics)
    people_xyz: NDArray[np.float64] = np.zeros((frames, 17, 3), np.float64)
    people_xyz[..., 0] = np.linspace(-.2, .2, 17)
    people_xyz[..., 1] = -4 + np.arange(frames)[:, None] * .01
    people_xyz[..., 2] = np.linspace(.5, 1.8, 17)
    human = np.stack([c.project(people_xyz)[0] for c in cameras]).astype(np.float32)[:, :, None]
    confidence = np.full(human.shape[:-1], .9, np.float32)
    observed = np.ones(human.shape[:3], bool)
    # A ball in play moves ~0.3 m per frame at 30 fps; a static one would be counted once by court_side.
    ball_xyz = np.c_[1 + np.arange(frames) * .05, -8 + np.arange(frames) * .3, np.ones(frames) * 1.4]
    ball_px = np.stack([c.project(ball_xyz)[0] for c in cameras]).astype(np.float32)
    ball_visible: NDArray[np.bool_] = np.ones((3, frames), bool)
    score: NDArray[np.float32] = np.full((3, frames), .9, np.float32)
    if empty:
        human, confidence, observed = human[:, :, :0], confidence[:, :, :0], observed[:, :, :0]
        ball_px[:] = 0
        ball_visible[:] = False
        score[:] = 0
    people = ObjectObservations(tuple(c.camera_id for c in cameras), (1280, 720), 30., human, confidence, observed, np.zeros((3, human.shape[2]), np.int64))
    balls = tuple(BallDetectionOutput(camera.camera_id, np.arange(frames, dtype=np.int64), ball_px[v], score[v], ball_visible[v],
                                      ball_visible[v].astype(np.uint8), "annotation_acceptance_not_probability", None) for v, camera in enumerate(cameras))
    return court, people, balls


def camera_stages(court: CourtKPResult, people: ObjectObservations, balls: tuple[BallDetectionOutput, ...]) -> dict[str, FixedStage]:
    """Fixed outputs of every camera-scoped node (court, ball, person detection/tracking/pose)."""
    from src.tennis_scene.pipeline.components.people.person_detection import (
        PersonDetectionModule,
        PersonDetectionOutput,
    )
    from src.tennis_scene.pipeline.components.people.person_features import (
        PersonAppearanceFeaturesModule,
        PersonAppearanceFeaturesOutput,
        PersonPoseFeaturesModule,
        PersonPoseFeaturesOutput,
    )
    from src.tennis_scene.pipeline.components.people.person_tracking import (
        PersonTrackingModule,
        PersonTrackingOutput,
    )
    from src.tennis_scene.pipeline.components.people.player_selection import (
        PlayerSelectionModule,
        PlayerSelectionOutput,
    )
    from src.tennis_scene.pipeline.components.people.pose_estimation import (
        PoseEstimationModule,
    )
    assert court.diagnostics is not None
    frames = people.num_frames
    stages: dict[str, FixedStage] = {}
    def fixed(name: str, io: ComponentIO[Any, Any], result: Any) -> None:
        stage = FixedStage(result)
        stage.io = io
        stages[name] = stage
    for v, camera in enumerate(people.camera_ids):
        local_court = CourtKPResult(court.keypoints[v:v+1, :1], court.visibility[v:v+1, :1], np.array([0], np.int32),
            {"output_keypoint_contract": "camera_view_v2", "temporal_policy": "static_first_frame",
             "cameras": [{"frames": [court.diagnostics["cameras"][v]["frames"][0]]}]})
        fixed(f"court_detection/{camera}", CourtKPModule.io, local_court)
        fixed(f"ball_detection/{camera}", BallDetectionModule.io, balls[v])
        count = people.uv_px.shape[2]
        boxes = np.zeros((count, frames, 4), np.float32)
        boxes[..., 2:] = 100
        fixed(f"person_detection/{camera}", PersonDetectionModule.io, PersonDetectionOutput(camera,
            np.arange(frames + 1, dtype=np.int64) * count, boxes.transpose(1, 0, 2).reshape(-1, 4), np.ones(frames * count, np.float32), np.arange(frames * count, dtype=np.int64)))
        detection = stages[f"person_detection/{camera}"].result
        fixed(f"person_pose_features/{camera}", PersonPoseFeaturesModule.io, PersonPoseFeaturesOutput(camera,
            detection.frame_offsets, detection.source_rows, np.zeros((frames * count, 17, 3), np.float32), 'a' * 64, 'b' * 64))
        fixed(f"person_appearance_features/{camera}", PersonAppearanceFeaturesModule.io, PersonAppearanceFeaturesOutput(camera,
            detection.frame_offsets, detection.source_rows, np.zeros((frames * count, 1280), np.float32),
            np.zeros(frames * count, bool), "clipreid_vitb16_market1501", "a" * 64, 'b' * 64, np.zeros((frames, 32), np.uint8)))
        fixed(f"person_tracking/{camera}", PersonTrackingModule.io, PersonTrackingOutput(camera,
            np.arange(count, dtype=np.int64), boxes, people.observed[v].T,
            tuple((i,) for i in range(count)), ()))
        tracks = stages[f"person_tracking/{camera}"].result
        origins = np.broadcast_to(np.arange(count, dtype=np.int64)[:, None], (count, frames)).copy()
        origins[~tracks.observed] = -1
        fixed(f"player_selection/{camera}", PlayerSelectionModule.io,
              PlayerSelectionOutput(camera, tracks.track_ids, tracks.observed, tracks, origins, {}))
        poses = people.select_views((v,))
        pose_boxes = np.zeros((*poses.observed.shape, 3), np.float32)
        pose_boxes[..., 2] = 100
        fixed(f"pose_estimation/{camera}", PoseEstimationModule.io, replace(poses, boxes_xys=pose_boxes))
    return stages


def patch_video_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frames: int = 24) -> tuple[Path, ...]:
    """Three fixture video files whose probe reports 1280x720 at 30 fps."""
    paths = tuple(tmp_path / f"cam{i}.mp4" for i in range(3))
    for path in paths:
        path.write_bytes(b"video fixture")
    monkeypatch.setattr("src.tennis_scene.pipeline.orchestration.source.probe_video_info", lambda _: VideoInfo(30., 1280, 720, frames))
    return paths


def project_fixture_player_boxes(stages: dict[str, Any]) -> None:
    """Put the selected box bottoms at the same moving ground point in all views."""
    centers = ([-8., -16., 9.], [8., -16., 9.], [5., 16., 9.])
    for i, center in enumerate(centers):
        camera = _camera(f"cam{i}", center)
        stage = stages[f"player_selection/{camera.camera_id}"]
        selection = stage.result
        frame = np.arange(selection.tracks.observed.shape[1])
        uv, front = camera.project(np.column_stack((.03 * frame, -7. + .18 * frame, np.zeros_like(frame))))
        assert front.all()
        box = np.column_stack((uv[:, 0] - 10., uv[:, 1] - 50., uv[:, 0] + 10., uv[:, 1]))
        stage.result = replace(selection, tracks=replace(selection.tracks, boxes_xyxy=box[None].astype(np.float32)))


class TrackIdentities(InferenceComponent[Any, Any]):
    """Stands in for the association on the fixture's placeholder boxes: equal tracker IDs are one player."""

    def __init__(self, camera_ids: tuple[str, ...]) -> None:
        from src.tennis_scene.pipeline.components.people.identity import (
            player_association_io,
        )
        self.io = player_association_io(camera_ids)
        self.calls = 0

    def process(self, request: Any) -> Any:
        from src.tennis_scene.pipeline.components.people.identity import (
            PlayerIdentitiesOutput,
        )
        self.calls += 1
        cameras = request.side.camera_ids
        tracks = {t.camera_id: t for t in request.tracks}
        carriers = max(len(t.track_ids) for t in request.tracks)
        local: NDArray[np.int64] = np.full((len(cameras), carriers), -1, np.int64)
        players: NDArray[np.int64] = np.full((len(cameras), carriers, request.source.num_frames), -1, np.int64)
        for row, camera in enumerate(cameras):
            count = len(tracks[camera].track_ids)
            local[row, :count] = tracks[camera].track_ids
            players[row, :count] = np.where(tracks[camera].observed, tracks[camera].track_ids[:, None], -1)
        return PlayerIdentitiesOutput(cameras, local, players, {"stand_in": True})

    def cache_identity(self) -> dict[str, Any]:
        return {'policy': 'equal_tracker_ids', 'inputs': tuple(self.io.inputs)}

    def model_specs(self) -> dict[str, ModelSpec[Any]]:
        return {}

    def process_with_models(self, inputs: Any, models: ModelBorrower) -> Any:
        return self.process(inputs)


def setup_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, empty: bool = False) -> tuple[TennisSceneOrchestrator, tuple[Path, ...], dict[str, Any]]:
    cfg = runtime(tmp_path)
    court, people, balls = inputs(empty=empty)
    stages: dict[str, Any] = dict(camera_stages(court, people, balls))
    stages["player_association"] = TrackIdentities(people.camera_ids)
    pipeline = TennisSceneOrchestrator(cfg, components=stages)
    paths = patch_video_probe(tmp_path, monkeypatch)
    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Automatic pipeline attempted human interaction")
    monkeypatch.setattr("builtins.input", forbidden)
    monkeypatch.setattr(cv2, "namedWindow", forbidden)
    return pipeline, paths, stages


def test_headless_declared_pipeline_and_disk_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline, paths, stages = setup_pipeline(tmp_path, monkeypatch)
    scene = pipeline.run(paths, video_role=PathRole.DATA, camera_ids=("cam0", "cam1", "cam2"), store_root=None)
    assert scene.schema_version == 3 and scene.num_frames == 24
    assert scene.metadata["court_reference"]["view_half_turns"] == [False, False, True]
    assert scene.player_kp_3d_vis is not None and scene.player_kp_3d_vis.all()
    assert scene.ball_3d_valid is not None and scene.ball_3d_valid.all()
    assert all(stage.calls == 1 for stage in stages.values())
    assert pipeline.last_runner is not None and pipeline.last_runner.statuses["court_side"] == "executed"
    side = pipeline.last_runner.output("court_side")  # the fixture's cam2 court is half-turned
    assert side.view_half_turns == (False, False, True) and len(side.hypotheses) == 4 and side.margin > .5
    assert pipeline.last_store is not None
    index_path = pipeline.last_store.index_path
    index = json.loads(index_path.read_text())
    assert index["exports"]["scene"]["inputs"] == {"event_detection": index["artifacts"]["event_detection"]}
    assert scene.metadata["ball_events"]["source"] == "rule"
    assert load_scene_result(index_path).schema_version == 3
    old = pipeline.last_runner.output("scene_assembly")
    assert old.schema_version == 2 and old.ball_event_frame is None
    np.testing.assert_array_equal(scene.ball_3d, old.ball_3d)
    assert scene.player_valid is not None and not scene.player_valid.any()
    pipeline.config = replace(pipeline.config, cache_source="load")
    again = pipeline.run(paths, video_role=PathRole.DATA, camera_ids=("cam0", "cam1", "cam2"), store_root=None)
    np.testing.assert_array_equal(again.ball_3d, scene.ball_3d)
    assert all(stage.calls == 1 for stage in stages.values())
    assert pipeline.last_runner is not None
    assert set(pipeline.last_runner.statuses.values()) == {"loaded"}
    output = tmp_path / "roundtrip.npz"
    save_scene_result(again, output)
    np.testing.assert_array_equal(load_scene_result(output).ball_3d, scene.ball_3d)


def test_placement_conditions_load_the_same_standard_player_triangulation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline, paths, stages = setup_pipeline(tmp_path, monkeypatch)
    options = {"video_role": PathRole.DATA, "camera_ids": ("cam0", "cam1", "cam2"), "store_root": None}
    pipeline.run(paths, **options)
    baseline = pipeline.last_runner
    assert baseline is not None and baseline.statuses["player_triangulation"] == "executed"
    source = baseline.nodes["player_triangulation"].context.source
    key = (source.clip_id, "player_triangulation")
    fixed_nodes = baseline.plan.target_nodes([key])
    expected = {node: document_digest(baseline.plan.decisions[node].identity) for node in fixed_nodes}
    assert expected[key] == baseline.references["player_triangulation"].execution_key
    assert set(baseline.plan.decisions[key].identity["settings"]) == {
        "enabled", "reprojection_px", "joint_confidence", "visibility",
    }

    placement_keys = {baseline.references["body_placement"].execution_key}
    for setting in ("orientation_mode=off", "solver_method=window_then_whole"):
        pipeline.config = runtime(tmp_path, overrides=(
            "execution.player_triangulation=load", f"player_reconstruction.placement.{setting}",
        ))
        pipeline.run(paths, **options)
        runner = pipeline.last_runner
        assert runner is not None
        assert runner.statuses["player_triangulation"] == "loaded"
        assert runner.references["player_triangulation"] == baseline.references["player_triangulation"]
        assert {node: document_digest(runner.plan.decisions[node].identity) for node in fixed_nodes} == expected
        assert all(runner.plan.decisions[node].action == "cached" for node in fixed_nodes - {key})
        assert runner.statuses["body_placement"] == "executed"
        placement_keys.add(runner.references["body_placement"].execution_key)
    assert len(placement_keys) == 3
    assert all(stage.calls == 1 for stage in stages.values())


def test_no_ball_observations_stop_at_the_side_decision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # No detector observations means zero supporting frames for court side.
    pipeline, paths, stages = setup_pipeline(tmp_path, monkeypatch, empty=True)
    with pytest.raises(ReconstructionUnavailable, match="insufficient_frames") as stopped:
        pipeline.run(paths, video_role=PathRole.DATA, camera_ids=("cam0", "cam1", "cam2"), store_root=None)
    assert stopped.value.reason == "court_side_insufficient_frames" and stopped.value.diagnostics["frames"] == 0
    assert pipeline.last_runner is not None and pipeline.last_runner.statuses["court_side"] == "failed"
    assert pipeline.last_receipt is not None and pipeline.last_receipt["error_reason"] == "court_side_insufficient_frames"
    assert pipeline.last_receipt["error_diagnostics"]["pair_frames"] == {"cam0-cam1": 0, "cam0-cam2": 0, "cam1-cam2": 0}


@pytest.mark.parametrize("include_ball", [False, True], ids=["player-only", "with-ball"])
def test_player_side_scene_plans_the_requested_ball_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, include_ball: bool,
) -> None:
    from src.tennis_scene.pipeline.recipes.assets import enabled_model_assets

    court, people, balls = inputs()
    stages: dict[str, Any] = {name: stage for name, stage in camera_stages(court, people, balls).items()
                              if include_ball or not name.startswith("ball_detection/")}
    project_fixture_player_boxes(stages)
    stages["player_association"] = TrackIdentities(people.camera_ids)
    enabled = "true" if include_ball else "false"
    cfg = runtime(tmp_path, overrides=("court_side.evidence=player", f"ball_detection.enabled={enabled}",
                                      f"ball_reconstruction.enabled={enabled}",
                                      *(("ball_detection.checkpoint=null",) if not include_ball else ())))
    assert ("ball" in enabled_model_assets(cfg)) is include_ball
    pipeline = TennisSceneOrchestrator(cfg, components=stages)
    scene = pipeline.run(patch_video_probe(tmp_path, monkeypatch), video_role=PathRole.DATA, camera_ids=people.camera_ids,
                         store_root=tmp_path / "player-store")
    assert scene.player_kp_3d_vis is not None and scene.player_kp_3d_vis.all()
    assert scene.ball_3d_valid is not None and scene.ball_3d is not None
    assert bool(scene.ball_3d_valid.any()) is include_ball and bool(scene.ball_3d.any()) is include_ball
    assert scene.metadata["court_reference"]["view_half_turns"] == [False, False, True]
    runner = pipeline.last_runner
    assert runner is not None
    expected_ball_nodes = {
        "ball_triangulation", *(f"ball_detection/{c}" for c in people.camera_ids), *(f"ball_points/{c}" for c in people.camera_ids),
    } if include_ball else set()
    assert {name for _, name in runner.plan.nodes if name.startswith("ball_")} == expected_ball_nodes
    assert all(runner.statuses[node] == "executed" for node in expected_ball_nodes)
    side_nodes = {name for _, name in runner.plan.target_nodes([(runner.clip_id, "court_side")])}
    assert side_nodes.isdisjoint(expected_ball_nodes)
    assert "player_association" not in side_nodes and "pose_estimation/cam0" not in side_nodes
    assert {f"player_selection/{camera}" for camera in people.camera_ids} <= side_nodes
    side = runner.output("court_side")
    assert side.view_half_turns == (False, False, True) and side.margin > .5


def test_single_ball_missing_views_remain_invalid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline, paths, stages = setup_pipeline(tmp_path, monkeypatch)
    for camera in ("cam1", "cam2"):
        result = stages[f"ball_detection/{camera}"].result
        result.observed[7] = False
        result.point_kind[7] = 0
        result.confidence[7] = 0
        result.uv_px[7] = 0
    scene = pipeline.run(paths, video_role=PathRole.DATA, camera_ids=("cam0", "cam1", "cam2"), store_root=None)
    assert scene.ball_3d_valid is not None and scene.ball_3d is not None
    assert not scene.ball_3d_valid[7] and scene.ball_3d_valid.sum() == 23
    assert not scene.ball_3d[7].any()


def test_v2_missing_mask_rejected_before_archive_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline, paths, _ = setup_pipeline(tmp_path, monkeypatch)
    scene = pipeline.run(paths, video_role=PathRole.DATA, camera_ids=("cam0", "cam1", "cam2"), store_root=None)
    scene.ball_3d_valid = None
    with pytest.raises(ValueError, match="ball_3d_valid"):
        save_scene_result(scene, tmp_path / "bad.npz")
    assert not (tmp_path / "bad.npz").exists()


@pytest.mark.parametrize("missing_hips", [False, True])
def test_selected_gvhmr_parameters_are_placed_and_resumed_without_reinference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing_hips: bool) -> None:
    from scipy.spatial.transform import Rotation

    from src.tennis_scene.pipeline.components.body.gvhmr import (
        GVHMRModule,
        GVHMROutput,
        RecoveredBody,
        RecoveredBodySegment,
    )
    from src.tennis_scene.pipeline.components.body.types import (
        BodyGeometry,
        BodyParameters,
    )
    pipeline, paths, stages = setup_pipeline(tmp_path, monkeypatch)
    if missing_hips:
        for camera in ("cam0", "cam1", "cam2"):
            stage = stages[f"pose_estimation/{camera}"]
            confidence = stage.result.confidence.copy()
            confidence[..., 11:13] = 0
            stage.result = replace(stage.result, confidence=confidence)
    cam = _camera("cam0", [-8., -16., 9.])
    class KnownBody:
        root_regressor = np.array([1., 0, 0, 0])
        calls = 0
        unloaded = False
        def recover(self, req):
            self.calls += 1
            assert req.source_frames.tolist() == list(range(24))
            assert req.keypoints.shape == (24, 17, 3)
            assert req.intrinsic.shape == (3, 3)
            return BodyParameters(np.zeros((24, 63), np.float32),
                Rotation.from_matrix(cam.rotation @ Rotation.from_euler("z", (.4 + .02 * req.source_frames)[:, None]).as_matrix()).as_rotvec().astype(np.float32),
                np.zeros((24, 10), np.float32),
                np.c_[req.source_frames, np.zeros((24, 2))].astype(np.float32))
        def reconstruct(self, params):
            count = len(params.transl)
            world: NDArray[np.float32] = np.zeros((count, 17, 3), np.float32)
            world[..., 0] = np.linspace(-.2, .2, 17)
            world[..., 1] = -4 + params.transl[:, 0, None] * .01
            world[..., 2] = np.linspace(.5, 1.8, 17)
            hip = world[:, 11:13].mean(1)
            rotation = Rotation.from_euler("z", (.4 + .02 * params.transl[:, 0])[:, None]).as_matrix()
            drift = np.c_[1.5 + .1 * params.transl[:, 0], np.full(count, .2), np.full(count, .1)]
            world = np.einsum("tij,tkj->tki", rotation, world-hip[:, None]) + hip[:, None] + drift[:, None]
            root = hip + drift + rotation @ np.array([.03, 0., -.05])
            verts = root[:, None] + np.einsum("tij,vj->tvi", rotation, np.array([[0., 0., 0.], [.1, 0., 0.], [0., .1, 0.], [0., 0., .1]]))
            return BodyGeometry((verts @ cam.rotation.T + cam.translation).astype(np.float32), (world @ cam.rotation.T + cam.translation).astype(np.float32))
        def load(self):
            pass
        def unload(self):
            self.unloaded = True
    body = KnownBody()
    class KnownGVHMR:
        io = GVHMRModule.io
        def cache_identity(self):
            return {'fixture': 'known_world_motion'}
        def process(self, inputs):
            return GVHMROutput(tuple(RecoveredBody(selected.person_id, selected.camera_id,
                tuple(RecoveredBodySegment(request.source_frames, body.recover(request), count)
                    for request, count in zip(selected.requests, selected.observed_samples, strict=True)))
                for selected in inputs.selection.selections))
    from src.tennis_scene.pipeline.components.body.hmr2_features import (
        HMR2FeaturesModule,
        HMR2FeaturesOutput,
    )
    class KnownFeatures:
        io = HMR2FeaturesModule.io
        def cache_identity(self):
            return {'fixture': 'empty_features_for_known_world_motion'}
        def process(self, inputs):
            return HMR2FeaturesOutput(inputs.source.clip_id, ())
    stages["hmr2_features"] = KnownFeatures()
    stages["gvhmr"] = KnownGVHMR()
    monkeypatch.setattr("src.tennis_scene.pipeline.components.body.body_placement.SmplGeometry", lambda config: body)
    config = replace(pipeline.config, enabled={**pipeline.config.enabled, "gvhmr": True}, processing_settings={**pipeline.config.processing_settings, "gvhmr": {"enabled": True}})
    materialize_assets(config.people.body_assets().values(), tmp_path)  # identity inputs of the real body_placement
    pipeline = TennisSceneOrchestrator(config, components=stages)
    scene = pipeline.run(paths, video_role=PathRole.DATA, camera_ids=("cam0", "cam1", "cam2"), store_root=None)
    assert scene.player_valid is not None and scene.player_valid.all()
    assert scene.player_heading_valid is not None and scene.player_heading_valid.all()
    assert scene.player_smpl_valid is not None and scene.player_smpl_valid.all()
    assert body.calls == 1 and body.unloaded
    expected = np.column_stack((np.full(24, np.linspace(-.2, .2, 17)[11:13].mean()), -4 + np.arange(24)*.01,
                                np.full(24, np.linspace(.5, 1.8, 17)[11:13].mean()))) + [.03, 0., -.05]
    np.testing.assert_allclose(scene.player_position[0], expected, atol=1e-4)
    np.testing.assert_allclose(scene.player_yaw[0], 0, atol=1e-4)
    np.testing.assert_array_equal(scene.smpl_body_pose, 0)
    assert scene.metadata["body_placement"]["players"]["0"]["scale"] == pytest.approx(1, abs=1e-5)
    if missing_hips:
        assert scene.player_kp_3d_vis is not None and not scene.player_kp_3d_vis[..., 11:13].any()
    pipeline.config = replace(config, cache_source="load")
    again = pipeline.run(paths, video_role=PathRole.DATA, camera_ids=("cam0", "cam1", "cam2"), store_root=None)
    np.testing.assert_array_equal(again.player_position, scene.player_position)
    assert body.calls == 1
    pipeline.config = replace(pipeline.config, player_placement=replace(config.player_placement, temporal_weight=.2))
    with pytest.raises(ValueError, match="identity"):
        pipeline.run(paths, video_role=PathRole.DATA, camera_ids=("cam0", "cam1", "cam2"), store_root=None)


def test_missing_detector_frames_remain_missing_through_triangulation_and_reload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.tennis_scene.pipeline.components.ball.ball_points import BallPointsOutput
    from src.tennis_scene.pipeline.storage.codec import ArtifactCodec

    pipeline, paths, stages = setup_pipeline(tmp_path, monkeypatch)
    for camera in ("cam0", "cam1", "cam2"):
        stage = stages[f"ball_detection/{camera}"]
        row = stage.result
        observed, kind = row.observed.copy(), row.point_kind.copy()
        observed[8:11], kind[8:11] = False, 2  # finite interpolated pixels must not enter geometry
        stage.result = replace(row, observed=observed, point_kind=kind)
    scene = pipeline.run(paths, video_role=PathRole.DATA, camera_ids=("cam0", "cam1", "cam2"), store_root=tmp_path / "store")
    assert scene.ball_3d_valid is not None
    assert not scene.ball_3d_valid[8:11].any()
    assert scene.ball_3d_valid[:8].all() and scene.ball_3d_valid[11:].all()
    runner = pipeline.last_runner
    assert runner is not None
    for camera in ("cam0", "cam1", "cam2"):
        points = runner.store.load(runner.references[f"ball_points/{camera}"], ArtifactCodec(BallPointsOutput))
        assert not points.observed[8:11].any()
        assert (points.uv_px[8:11] == 0).all()
        assert runner.references[f"ball_points/{camera}"].version == 5
    pipeline.config = replace(pipeline.config, cache_source="load")
    loaded = pipeline.run(paths, video_role=PathRole.DATA, camera_ids=("cam0", "cam1", "cam2"), store_root=tmp_path / "store")
    np.testing.assert_array_equal(loaded.ball_3d_valid, scene.ball_3d_valid)
    np.testing.assert_array_equal(loaded.ball_3d, scene.ball_3d)
    assert pipeline.last_runner is not None and set(pipeline.last_runner.statuses.values()) == {"loaded"}


def test_load_rejects_historical_filtered_ball_points(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.tennis_scene.pipeline.storage.codec import ArtifactCodec

    pipeline, paths, _ = setup_pipeline(tmp_path, monkeypatch)
    store_root = tmp_path / "store"
    pipeline.run(paths, video_role=PathRole.DATA, camera_ids=("cam0", "cam1", "cam2"), store_root=store_root)
    runner = pipeline.last_runner
    assert runner is not None
    # An archived v2 reference is rejected by its declared schema before payload decoding.
    runner.store.publish("ball_points/cam0", {"historical_filtered": True}, ArtifactCodec(dict),
                         schema="ball_points", version=2, identity={"legacy": True}, dependencies={}, provenance={"origin": "import"})
    pipeline.config = replace(pipeline.config, cache_source="load")
    with pytest.raises(ValueError, match="Loaded component contract mismatch: ball_points/cam0"):
        pipeline.run(paths, video_role=PathRole.DATA, camera_ids=("cam0", "cam1", "cam2"), store_root=store_root)


def test_ball_points_method_change_reuses_the_detector_and_stores_reselection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.tennis_scene.pipeline.components.ball.selection.contracts import (
        SelectionReason,
    )
    from src.tennis_scene.pipeline.input_assembly.observations import gather_balls
    from src.tennis_scene.pipeline.orchestration.source import build_clip_source
    from src.tennis_scene.pipeline.recipes.standard import standard_definition
    from src.tennis_scene.pipeline.runtime.runner import ComponentRunner
    from src.tennis_scene.pipeline.storage.clip_store import ClipStore
    from src.utils.io import json_value
    from tests.support.tennis_scene.ball_selection import synthetic_evidence

    pipeline, paths, stages = setup_pipeline(tmp_path, monkeypatch)
    source = build_clip_source(paths, ("cam0", "cam1", "cam2"))
    frames: NDArray[np.int64] = np.arange(source.num_frames, dtype=np.int64)
    timestamps = frames.astype(np.float64) / source.fps
    monkeypatch.setattr("src.tennis_scene.pipeline.input_assembly.ball_points.read_video_timestamps",
                        lambda path, **kwargs: timestamps.copy())
    maps: NDArray[np.float32] = np.zeros((len(frames), 36, 64), np.float32)
    maps[frames, 6, 5 + frames] = .91
    maps[8, 30, 55], maps[8, 6, 13] = .99, .72
    maps[10] = 0
    evidence = synthetic_evidence(maps, source.size)
    observed = ~np.isin(frames, [8, 10])
    uv = np.column_stack(((5 + frames) * 1279 / 63, np.full(len(frames), 6 * 719 / 35))).astype(np.float32)
    detections = BallDetectionOutput(
        "cam0", frames, np.where(observed[:, None], uv, 0), np.where(observed, .91, 0).astype(np.float32),
        observed, observed.astype(np.uint8), "model_score", evidence,
    )
    stages["ball_detection/cam0"].result = detections
    store = ClipStore(tmp_path / "selector-store", json_value(source))
    current = ComponentRunner(standard_definition(pipeline.config, source, code_identity="test", overrides=stages), store)
    node, detector = "ball_points/cam0", "ball_detection/cam0"
    current.run([node])
    baseline = current.output(node)
    assert baseline.selection.reason[8] == SelectionReason.LINEAR_GATE
    assert not baseline.observed[8] and baseline.selection.candidates.eligible[8, 0]

    wasb = runtime(tmp_path, overrides=("ball_points.method=wasb", "ball_points.max_candidates=8", "execution.ball_detection=load"))
    selected = ComponentRunner(standard_definition(wasb, source, code_identity="test", overrides=stages), store)
    selected.run([node])
    assert selected.references[detector] == current.references[detector]
    assert selected.references[node].execution_key != current.references[node].execution_key
    assert selected.statuses == {detector: "loaded", node: "executed"}
    assert stages[detector].calls == 1
    points = selected.output(node)
    assert points.selection.selected_index[8] == 1 and points.selection.selected_rank[8] == 2
    assert points.selection.reselected[8] and points.confidence[8] == np.float32(.72)
    np.testing.assert_allclose(points.selection.before_loess_uv_px[8], uv[8], atol=1e-4)
    np.testing.assert_array_equal(points.selection.timestamps_s, timestamps)
    assert not points.smoothing.consensus_supported.any()
    assert points.smoothing.interpolated[10] and not points.observed[10]
    assert (points.uv_px[10] == 0).all() and points.confidence[10] == 0
    one_camera = replace(source, videos=source.videos[:1])
    assert not gather_balls(one_camera, {"ball_cam0": points}).observed[0, 10, 0]

    tracklet_args = ("ball_points.method=tracklet_dp", "ball_points.max_candidates=8")
    unmodified = runtime(tmp_path, overrides=tracklet_args)
    no_turns = runtime(tmp_path, overrides=(*tracklet_args, "ball_points.tracklet_dp.enable_turns=false"))
    before, after = ({n.name: n.settings for n in standard_definition(cfg, source, code_identity="test", overrides=stages)}
                     for cfg in (unmodified, no_turns))
    assert before[detector] == after[detector]
    assert before[node]["tracklet_dp"]["enable_turns"] and not after[node]["tracklet_dp"]["enable_turns"]
