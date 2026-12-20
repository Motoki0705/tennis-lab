"""Headless end-to-end orchestration with known cameras and deterministic predictors."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from numpy.typing import NDArray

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


def runtime(tmp_path: Path, *, overrides: tuple[str, ...] = (), legacy_people: bool = True) -> PipelineRuntimeConfig:
    config_dir = Path(__file__).parents[4] / "src/tennis_scene/configs"
    # This harness uses the legacy store shape and DINO/ViTPose test doubles.
    people = ("people_models.detector=dino", "people_models.pose=vitpose-h") if legacy_people else ()
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name="pipeline", overrides=[
            "device=cpu", "people_runtime=pytorch", "gvhmr.enabled=false", f"paths.data_root={tmp_path}",
            f"paths.artifact_root={tmp_path}", f"paths.output_root={tmp_path}",
            f"paths.checkpoint_root={tmp_path / 'ckpt'}", f"paths.external_asset_root={tmp_path / 'third_party'}",
            "output_directory=run", "cache.directory=stages", "event_detection.method=rule",
            *people, *overrides,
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


def test_no_ball_observations_stop_at_the_side_decision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # No detector observations means zero supporting frames for court side.
    pipeline, paths, stages = setup_pipeline(tmp_path, monkeypatch, empty=True)
    with pytest.raises(ReconstructionUnavailable, match="insufficient_frames") as stopped:
        pipeline.run(paths, video_role=PathRole.DATA, camera_ids=("cam0", "cam1", "cam2"), store_root=None)
    assert stopped.value.reason == "court_side_insufficient_frames" and stopped.value.diagnostics["frames"] == 0
    assert pipeline.last_runner is not None and pipeline.last_runner.statuses["court_side"] == "failed"
    assert pipeline.last_receipt is not None and pipeline.last_receipt["error_reason"] == "court_side_insufficient_frames"
    assert pipeline.last_receipt["error_diagnostics"]["pair_frames"] == {"cam0-cam1": 0, "cam0-cam2": 0, "cam1-cam2": 0}


def test_current_ball_points_uses_gated_detector_observations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.tennis_scene.pipeline.components.ball.selection.contracts import (
        SelectionReason,
    )
    from src.tennis_scene.pipeline.orchestration.source import build_clip_source
    from src.tennis_scene.pipeline.recipes.standard import standard_definition
    from src.tennis_scene.pipeline.runtime.runner import ComponentRunner
    from src.tennis_scene.pipeline.storage.clip_store import ClipStore
    from src.utils.io import json_value
    from tests.support.tennis_scene.ball_selection import synthetic_evidence

    pipeline, paths, stages = setup_pipeline(tmp_path, monkeypatch)
    source = build_clip_source(paths, ("cam0", "cam1", "cam2"))
    frames: NDArray[np.int64] = np.arange(source.num_frames, dtype=np.int64)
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
    node = "ball_points/cam0"
    current.run([node])
    points = current.output(node)
    assert points.selection.method == "current"
    assert points.selection.reason[8] == SelectionReason.LINEAR_GATE
    assert points.selection.candidates.eligible[8, 0]
    assert points.selection.selected_index[[7, 8, 10]].tolist() == [0, -1, -1]
    assert points.observed[[7, 8, 10]].tolist() == [True, False, False]
    np.testing.assert_array_equal(points.confidence[[7, 8, 10]], np.array([.91, 0, 0], np.float32))
    np.testing.assert_array_equal(points.selection.before_loess_uv_px[7], uv[7])
    assert points.selection.timestamps_s is None
    assert points.selection.track_start is None
