from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.archive import load_scene_result, save_scene_result
from src.tennis_scene.pipeline.orchestration.orchestrator import TennisSceneOrchestrator
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.utils.configuration import PathRole
from tests.unit.tennis_scene.pipeline.test_auto_pipeline import (
    TrackIdentities,
    _camera,
    camera_stages,
    inputs,
    materialize_assets,
    patch_video_probe,
    project_fixture_player_boxes,
    runtime,
    setup_pipeline,
)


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
