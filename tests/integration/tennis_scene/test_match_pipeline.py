"""Exercise match build coordination with tiny media and synthetic inference."""

from __future__ import annotations

import hashlib
import json
import os
import re
import select
import shutil
import socket
import subprocess
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from omegaconf import OmegaConf

import src.tennis_scene.configuration.pipeline as pipeline_configuration
import src.tennis_scene.pipeline.recipes.assets as assets
from src.tasks.base.annotation.workers.processes import open_pidfd
from src.tasks.court_detection.geometry.video_shared.candidates import (
    read_frozen_candidates,
)
from src.tasks.court_detection.inference import regions
from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match
from src.tennis_scene.analytics.match_build.build import PolicyChoice
from src.tennis_scene.analytics.player_observations.candidates import build_observations
from src.tennis_scene.analytics.player_observations.inputs import (
    FrozenInputs as AnalyticsInputs,
)
from src.tennis_scene.analytics.point_outcome.ground_truth import ClipTimeline
from src.tennis_scene.analytics.point_outcome.sequence.match import observe_match
from src.tennis_scene.ball_events.annotation import read_event_annotation
from src.tennis_scene.ball_positions import MatchBallPositions
from src.tennis_scene.human_annotation.project import (
    Clip,
    ClipScore,
    ClipSource,
    HumanAnnotationProject,
    MatchSettings,
)
from src.tennis_scene.human_annotation.storage import (
    StaleAnnotationError,
    save_annotation,
)
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_manifest import (
    read_match_inventory,
    register_point_review,
    verify_match_manifest,
)
from src.tennis_scene.match_pipeline import __main__ as command
from src.tennis_scene.match_pipeline import (
    ai_annotation,
    clip_stages,
    gpu_worker,
    publication,
    reconstruction,
)
from src.tennis_scene.match_pipeline import geometry as geometry_stage
from src.tennis_scene.match_pipeline import inputs as input_stage
from src.tennis_scene.match_pipeline import reconstruction as reconstruction_stage
from src.tennis_scene.match_pipeline.deadline import supervise
from src.tennis_scene.match_pipeline.gpu_queue import GPUStage, MatchGPUQueue
from src.tennis_scene.match_pipeline.progress import MatchProgress, StageResult
from src.tennis_scene.multiview_pose.inputs import SavedPoseInputs
from src.tennis_scene.multiview_scene.configuration import MultiviewSceneConfig
from src.tennis_scene.multiview_scene.inputs import (
    INPUT_NODE,
    RECIPE,
    FrozenInputs,
    read_inputs,
)
from src.tennis_scene.multiview_scene.recipe import (
    FrozenInput,
    ViewInputs,
    adapter_settings,
)
from src.tennis_scene.pipeline.components.court.camera_geometry import (
    CalibrationSet,
    LocalCourtCalibration,
)
from src.tennis_scene.pipeline.components.court.court_calibration import (
    CourtCalibrationOutput,
)
from src.tennis_scene.pipeline.components.court.court_kp import CourtKPResult
from src.tennis_scene.pipeline.components.scene.assembly import assemble_automatic_scene
from src.tennis_scene.pipeline.contracts import AssemblyContext, ComponentIO, InputPort
from src.tennis_scene.pipeline.imports import external_ball_geometry
from src.tennis_scene.pipeline.orchestration.identity_publication import (
    publish_tracked_video,
)
from src.tennis_scene.pipeline.provenance.video_artifact import VideoArtifactConfig
from src.tennis_scene.pipeline.runtime.execution_plan import (
    ClipExecution,
    ComponentNode,
)
from src.tennis_scene.pipeline.runtime.inference_runtime import ModelSpec
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_source import read_scene_source
from src.tennis_scene.pipeline.video_court_side import prepare as side_build
from src.tennis_scene.pipeline.video_court_side.artifact import (
    VideoCourtSideArtifact,
)
from src.tennis_scene.player_identity.descriptors import ClipAppearance
from src.tennis_scene.player_identity.linking import ClipDescriptors, link_players
from src.tennis_scene.player_identity.linking_config import (
    CLIP_CACHED,
    PlayerIdentityLinkingConfig,
)
from src.tennis_scene.point_outcome_review import prepare_review
from src.tennis_scene.point_outcomes import (
    read_match_point_outcomes,
    review_input_sha256,
)
from src.tennis_scene.schema import SceneResult
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.checksum import dual_sha256
from src.utils.configuration import PathRole
from src.utils.io import json_value, write_json_atomic
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import ScoreCount
from src.utils.video import VideoInfo, VideoWriter, read_video_frame
from tests.support.tasks.court_detection.inference.unified_predictor_fixtures import (
    geometry_prediction,
    known_court_predictor,
)
from tests.support.tennis_scene.clip_stages import CallingThreadPool
from tests.support.tennis_scene.pipeline.auto_pipeline import materialize_assets
from tests.support.tennis_scene.video_dataset import write_clip_metadata
from tests.unit.tennis_scene.multiview_pose.test_reconstruct import (
    cameras,
    observed_inputs,
    person,
)

CLIPS = ("clip_000", "clip_001", "clip_002")
CLIP = CLIPS[0]
CAMERAS = ("cam0", "cam1", "cam2")


def _source(layout: MatchLayout, *, supply_scores: bool = False) -> None:
    layout.raw_dir.mkdir(parents=True)
    for index, camera in enumerate(CAMERAS):
        with VideoWriter(layout.raw_video(camera), fps=30000 / 1001) as writer:
            for value in (20, 80, 160, 210) * len(CLIPS):
                pixel = np.array(
                    [value + index, value + index + 9, value + index + 35], np.uint8
                )
                writer.write_frame(np.broadcast_to(pixel, (48, 64, 3)).copy())
    save_annotation(
        layout,
        HumanAnnotationProject(
            match_id=layout.match_id,
            match=MatchSettings("A", "B", ScoringRules.soft_tennis(9), "A"),
            sources=[
                ClipSource(layout.raw_video(camera), camera, 0.0) for camera in CAMERAS
            ],
            clips=[
                Clip(
                    name,
                    section * 0.14,
                    section * 0.14 + 0.1,
                    key=name,
                    score=ClipScore(
                        "confirmed", ScoreCount(), "anchor", "A", "manual", "B", ""
                    )
                    if section == 0
                    else ClipScore(
                        "unknown",
                        ScoreCount(),
                        "anchor",
                        "A",
                        "manual",
                        None,
                        "Fixture uncertainty",
                    )
                    if supply_scores
                    else None,
                )
                for section, name in enumerate(CLIPS)
            ],
        ),
    )


def _accept(*_):
    """Pass every check. Unlike a lambda, this can travel to a worker."""


def _camera_fixture(monkeypatch, calls):
    oriented = tuple(
        replace(
            camera, intrinsic=np.diag([64 / 1280, 48 / 720, 1.0]) @ camera.intrinsic
        )
        for camera in cameras()
    )
    # Two players occupy opposite ends and share the complete three-frame grid.
    group = np.stack((person() + [-0.5, -3, 0], person() + [0.5, 3, 0]))
    poses = observed_inputs(oriented, [[group] * 3] * 3)
    turns = (False, False, True)
    local = CalibrationSet(
        tuple(
            LocalCourtCalibration(camera.half_turned(turn), i, 0, np.eye(3), 0.1)
            for i, (camera, turn) in enumerate(zip(oriented, turns, strict=True))
        ),
        {},
    )
    refs = [
        {
            "dataset_id": "match_001",
            "video_id": "match_001",
            "camera_id": camera,
            "artifact_digest": "a" * 64,
            "drift_digest": None,
        }
        for camera in CAMERAS
    ]
    calibration = CourtCalibrationOutput(
        CourtKPResult(
            np.zeros((3, 3, 14, 2), np.float32),
            np.zeros((3, 3, 14), np.float32),
            np.arange(3, dtype=np.int32),
            {"temporal_policy": "static_video_shared_broadcast", "shared_courts": refs},
        ),
        local,
        CAMERAS[0],
        dict.fromkeys(CAMERAS),
    )
    court: Any = SimpleNamespace(
        digest="a" * 64,
        manifest={
            "dataset_id": "match_001",
            "video_id": "match_001",
            "cameras": dict.fromkeys(CAMERAS, "a" * 64),
        },
        check_source=_accept,
        verify=_accept,
    )

    def observe(clips, *_):
        calls.append("observe")
        for clip in clips:
            store = ClipStore(clip.inputs.scene_dir, json_value(clip.media.source))

            def save(node, value, schema, version, deps=None, *, store=store):
                return store.publish(
                    node,
                    value,
                    ArtifactCodec(type(value)),
                    schema=schema,
                    version=version,
                    identity={"fixture": node},
                    dependencies=deps or {},
                    provenance={},
                )

            save("court_calibration", calibration, "local_court_calibration", 1)
            for camera, detection, pose in zip(
                CAMERAS, poses.detections, poses.poses, strict=True
            ):
                det = save(
                    f"person_detection/{camera}", detection, "person_detections", 2
                )
                save(
                    f"person_pose_features/{camera}",
                    pose,
                    "person_pose_features",
                    2,
                    {"detections": det},
                )
        return StageResult(())

    pinned_court = {}

    def build_side(match, clips, runtime, _, code):
        calls.append("build_court_side")
        court.cameras = {
            camera: {"sources": {clip.media.source.clip_id for clip in clips}}
            for camera in CAMERAS
        }
        for name in CLIPS:
            assert match.ball_positions_json(name).is_file()
            assert not match.ball_events_json(name).exists()
        # This entry-point fixture has two active frames on its three-frame grid.
        runtime = replace(runtime, court_side=replace(runtime.court_side, min_frames=2))
        result = geometry_stage.build_court_side(match, clips, runtime, court, code)
        side = VideoCourtSideArtifact.load(
            match.court_side_store, result.details["side"]
        )
        assert side.output().view_half_turns == turns
        assert result.details["clips_using_video_decision"] == {}
        assert all(row.scored_frame_indices == (0, 1) for row in side.clips.values())
        pinned_court["value"] = external_ball_geometry.PinnedBallCourt(side, court)
        return result

    def pose_inputs(root, _):
        store = StoreReader(root / "scene.json")
        source = read_scene_source(root, store.source)
        shared = pinned_court["value"].side
        return SavedPoseInputs(
            replace(poses, source=source),
            {
                name: store_ref
                for name, store_ref in ClipStore(root, store.source)
                .references()
                .items()
                if name == "court_calibration"
                or name.startswith(("person_detection/", "person_pose_features/"))
            },
            {
                "digest": shared.digest,
                "diagnostics_digest": shared.decision.diagnostics_digest,
                "court_digest": shared.decision.court_digest,
                "drift_digest": None,
                "calibration_digest": shared.decision.calibration_digest,
                "reference_camera": CAMERAS[0],
                "view_half_turns": list(turns),
                "evidence": "ball",
            },
            ("dino", "vitpose_h"),
        )

    monkeypatch.setattr(geometry_stage, "observe", observe)
    monkeypatch.setattr(command, "build_court_side", build_side)
    monkeypatch.setattr(side_build, "require_accepted_courts", lambda *_: None)
    monkeypatch.setattr(
        external_ball_geometry.PinnedBallCourt, "load", lambda *_: pinned_court["value"]
    )
    monkeypatch.setattr(
        external_ball_geometry, "require_accepted_courts", lambda *_: None
    )
    monkeypatch.setattr(reconstruction, "read_saved_inputs", pose_inputs)
    for module in (clip_stages, geometry_stage):
        monkeypatch.setattr(module, "CpuPool", CallingThreadPool)
    return oriented


class _FixtureSceneInputs:
    version = 1

    def assemble(self, _context, artifacts):
        return artifacts["tracked"]


class _FixtureTrackedScene:
    io = ComponentIO(
        "scene_assembly",
        FrozenInputs,
        SceneResult,
        {"tracked": InputPort(INPUT_NODE)},
        "scene_result",
        2,
    )

    def __init__(self, source, pins):
        self.source = source
        self.pins = pins

    def process(self, inputs):
        source, people = self.source, inputs.people
        assert people.sides == (-1, 1)
        assert people.grouped.visibility.any(axis=(1, 2, 3)).all()
        return assemble_automatic_scene(
            video_paths=source.paths,
            camera_ids=source.camera_ids,
            info=VideoInfo(source.fps, *source.size, source.num_frames),
            court=inputs.calibration.court,
            active_indices=(0, 1, 2),
            geometry=inputs.alignment.geometry,
            grouped_people=people.grouped,
            skeleton=people.skeleton,
            players=None,
            ball=inputs.ball,
            metadata={
                "status": "ok",
                "pipeline_contract": "declared_components_v1",
                "dataset_clip_id": source.clip_id,
                "player_reconstruction_method": RECIPE,
                "players_per_side": self.pins["players_per_side"],
                "reused_ball": self.pins["ball"],
                "reused_alignment": self.pins["alignment"],
                "external_ball": self.pins["external_ball"],
            },
        )


def _without_body_inference(prepared, cfg, implementation, *, prepare_only):
    assert not prepare_only
    source = prepared.source
    imported, scene = FrozenInput(), _FixtureTrackedScene(source, prepared.pins)
    context = AssemblyContext(source)
    nodes = [
        ComponentNode(
            INPUT_NODE,
            imported,
            imported.io,
            ViewInputs(),
            {},
            context,
            {},
            implementation,
            "load",
            required_import_identity={
                "recipe": RECIPE,
                "pins": prepared.pins,
                "adapter_settings": adapter_settings(cfg, implementation),
            },
        ),
        ComponentNode(
            "scene_assembly",
            scene,
            scene.io,
            _FixtureSceneInputs(),
            {"tracked": INPUT_NODE},
            context,
            {},
            implementation,
        ),
    ]
    return ClipExecution(
        source.clip_id, nodes, prepared.store, scene_node="scene_assembly"
    )


def _estimate() -> dict:
    return {
        "reference_camera": "cam1",
        "ball": {
            camera: [
                {"frame": 0, "state": "observed", "xy": [22, 24]},
                {"frame": 1, "state": "estimated", "xy": [23, 25]},
                {"frame": 2, "state": "no_active_ball", "xy": None},
            ]
            for camera in CAMERAS
        },
        "events": [
            {
                "id": "serve",
                "kind": "shot",
                "subtype": "serve_overhead",
                "frame": 0,
                "frame_uncertainty": 0,
                "status": "certain",
                "cameras": ["cam1"],
                "evidence": "Overhead strike",
                "player_hint": "far",
                "in_point": True,
            },
            {
                "id": "net",
                "kind": "net",
                "subtype": "net_fault",
                "frame": 2,
                "frame_uncertainty": 0,
                "status": "certain",
                "cameras": ["cam2"],
                "evidence": "Change at the tape",
                "player_hint": None,
                "in_point": True,
            },
        ],
        "excluded_events": [],
        "unlabelable": [{"start": 1, "end": 1, "reason": "Ball obscured"}],
        "notes": "",
        "point_outcome": {
            "terminal_cause": "net_error",
            "cause_detail": None,
            "undetermined_reason": None,
            "deciding_contact_event_id": "serve",
            "terminal_event_id": "net",
            "terminal_frame": 2,
            "winner": "receiver",
            "winner_end": "near",
            "confidence": "high",
            "rationale": "The ball hit the tape.",
            "evidence": {"cameras": ["cam2"], "frames": [2]},
            "serve_attempts": [
                {
                    "serve_number": 1,
                    "replay_index": 0,
                    "result": "fault",
                    "fault_cause": "net",
                    "source_event_id": "serve",
                },
            ],
        },
    }


@pytest.mark.system_deps
def test_match_command_resumes_from_raw_edits_and_creates_inventory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = MatchLayout(tmp_path / "match_001")
    output = MatchLayout(tmp_path / "output" / "match_001")
    workspace = output.root.parent / ".match_001-build"
    working = MatchLayout(workspace / "working" / output.match_id)
    _source(source, supply_scores=True)
    original = {
        p.relative_to(source.root): p.read_bytes()
        for p in source.root.rglob("*")
        if p.is_file()
    }
    calls: list[str] = []
    state = {"interrupt": True, "interrupt_linking": True}
    monkeypatch.delenv("TENNIS_RUN_ID", raising=False)
    monkeypatch.delenv("TENNIS_GPU_RESOURCE", raising=False)

    class BallBeforeClocks(StoreReader):
        def descriptor(self, node: str) -> dict[str, Any]:
            document = json.loads(json.dumps(super().descriptor(node)))
            if node == "scene_assembly":
                del document["payload"]["metadata"]["external_ball"]["camera_clock"]
            return document

    def read_one_clock(clip, scene, *stores, **settings):
        with pytest.raises(ValueError, match="different camera clocks"):
            read_inputs(clip, BallBeforeClocks(scene.index_path), *stores, **settings)
        return read_inputs(clip, scene, *stores, **settings)

    monkeypatch.setattr(reconstruction_stage, "read_inputs", read_one_clock)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "caller-selection")
    monkeypatch.delenv("TENNIS_LAB_DINO_EXTENSION", raising=False)
    monkeypatch.setattr(command, "checkout_identity", lambda _: ("a" * 40, "b" * 64))
    monkeypatch.setattr(
        "src.tasks.base.annotation.reproducibility.checkout_identity", command.checkout_identity
    )
    monkeypatch.setattr(command, "source_digests", lambda _: {"fixture": "c" * 64})

    def require_no_ball(*_, **__):
        pytest.fail("The match tried to construct or bind its neural ball detector")

    def model_identity(runtime):
        assert runtime.people.selection == ("rfdetr-l", "rtmpose-x")
        assert runtime.people.detector_runtime.precision == runtime.people.pose_runtime.precision == "fp16"
        assert runtime.people.detector_runtime.engines and runtime.people.pose_runtime.engines
        assert all(part.backend.precision == "fp16" and part.backend.engines for part in (
            runtime.people.runtime.hmr2, runtime.people.runtime.clip_reid, runtime.people.runtime.gvhmr,
        ))
        assert "ball" not in assets.enabled_model_assets(runtime)
        return {"assets": "fixture"}

    monkeypatch.setattr(
        pipeline_configuration, "build_ball_detection_config", require_no_ball
    )
    monkeypatch.setattr(assets, "BallDetectionModule", require_no_ball)
    monkeypatch.setattr(command, "match_model_identity", model_identity)
    for module in (command, geometry_stage):
        monkeypatch.setattr(module, "bind_court", lambda match, cfg, _: (None, cfg))
    oriented = _camera_fixture(monkeypatch, calls)
    monkeypatch.setattr(reconstruction, "make_clip_execution", _without_body_inference)

    monkeypatch.setattr(
        regions, "region_proposals", lambda _: ((0, 0, 64, 48), (11, 7, 63, 46))
    )

    def predict(crop, **_options):
        status = "joint_optimization_failed" if crop.shape[1] == 64 else "ok"
        return geometry_prediction(status=status)

    court_model = ModelSpec(
        "court",
        {},
        "fixture",
        "cpu",
        "float32",
        {},
        lambda: known_court_predictor(predict),
    )
    monkeypatch.setattr(
        geometry_stage.CourtKPModule, "model_specs", lambda _: {"court": court_model}
    )
    monkeypatch.setattr(geometry_stage.CourtKPModule, "asset_identities", lambda _: {})

    active: list[GPUStage] = []
    reserved = []
    shared_by = []

    def queued(queue, stage, payload):
        assert not active
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
        assert queue.cuda_devices == "caller-selection"
        reserved.append(stage.value)
        shared_by.append(queue.processes)
        active.append(stage)
        try:
            return gpu_worker.compute_stage(
                gpu_worker.execute_stage,
                stage,
                queue.workspace,
                json_value(payload),
                queue.processes_of(stage),
            )
        finally:
            active.pop()

    monkeypatch.setattr(MatchGPUQueue, "run", queued)
    # The fixtures exist only in this process, so it computes every share itself.
    monkeypatch.setattr(
        gpu_worker,
        "call_in_processes",
        lambda function, inputs: [function(*arguments) for arguments in inputs],
    )

    actual_seed = geometry_stage.seed_courts

    def seed(*args) -> StageResult:
        assert active == [GPUStage.COURT_SEEDS]
        calls.append("seed_courts")
        result: StageResult = actual_seed(*args)
        return result

    monkeypatch.setattr(geometry_stage, "seed_courts", seed)

    actual_observe = geometry_stage.observe
    observed = Event()

    def observe(*args):
        assert active == [GPUStage.OBSERVATIONS]
        result = actual_observe(*args)
        observed.set()
        return result

    monkeypatch.setattr(geometry_stage, "observe", observe)

    def prepare_court(config, resolver, **_options):
        request = json.loads(config.request.read_bytes())
        assert (
            resolver.resolve(PathRole.DATA, request["match_directory"]) == working.root
        )
        assert set(request["candidate_manifests"]) == set(CAMERAS)
        for camera, ref in request["candidate_manifests"].items():
            seed_path = resolver.resolve(PathRole.ARTIFACT, ref["path"])
            assert seed_path == workspace / "court" / f"{camera}.json"
            assert dual_sha256(seed_path) == ref["sha256"]
        return SimpleNamespace(
            digest="c" * 64,
            cameras={camera: {"status": "accepted"} for camera in CAMERAS},
        )

    def build_court(*args) -> StageResult:
        assert not active
        calls.append("build_court")
        result: StageResult = geometry_stage.build_court(*args)
        return result

    monkeypatch.setattr(command, "build_court", build_court)
    monkeypatch.setattr(geometry_stage, "prepare_video_court", prepare_court)

    def sample(frame_count, numerators, denominator):
        assert (frame_count, numerators, denominator) == (3, [1, 3, 7, 8, 9], 10)
        return (1,)

    def drift(*_, frame_plan, **__):
        assert frame_plan == {
            camera: {working.clip_id(name): [1] for name in CLIPS} for camera in CAMERAS
        }
        return SimpleNamespace(drift=SimpleNamespace(digest="d" * 64))

    monkeypatch.setattr(geometry_stage, "sample_indices", sample)
    monkeypatch.setattr(geometry_stage, "build_video_drift", drift)
    monkeypatch.setattr(
        geometry_stage,
        "clip_report",
        lambda *_: {
            "status": "failed",
            "frames": [
                {"frame_index": 1, "status": "failed", "reason": "drift_unobservable"}
            ],
        },
    )
    monkeypatch.setattr(publication, "_court_files", lambda _: set())

    for stage in (
        "prepare_inputs",
        "export_media",
        "build_camera_clock",
        "candidates_and_tracks",
        "prepare_geometry",
        "triangulate",
        "adopt_tracked_scene",
        "publish_events",
        "record_court_sides",
    ):
        actual = getattr(command, stage)

        def counted(*args, name=stage, function=actual, **kwargs):
            assert not active
            assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
            if name not in ("prepare_inputs", "export_media"):
                calls.append(name)
            return function(*args, **kwargs)

        monkeypatch.setattr(command, stage, counted)

    actual_body = reconstruction.build_tracked_scenes

    def body(*args):
        assert active == [GPUStage.TRACKED_SCENES]
        calls.append("build_tracked_scenes")
        # What a process leaves behind that was killed in an earlier attempt.
        scene = MatchLayout(args[3] / args[0].match_id).clip_scene_dir(CLIP)
        unfinished = scene / "exports/.writing-killed/scene.npz"
        unfinished.parent.mkdir(parents=True, exist_ok=True)
        unfinished.touch()
        return actual_body(*args)

    monkeypatch.setattr(reconstruction, "build_tracked_scenes", body)

    simultaneous = Barrier(3, timeout=30)
    attempts: dict[str, int] = dict.fromkeys(CLIPS, 0)

    def codex(argv, work, prompt, log, stderr, detail, limit, *, check_directory):
        name = work.name
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
        attempts[name] += 1
        scratch = work / "tmp" / "trajectory.json"
        if attempts[name] == 1:
            simultaneous.wait()
            assert observed.wait(30), "The court and people wait for the annotation"
            assert {p.name for p in work.iterdir() if p != check_directory} == {
                "prompt.md",
                "SCHEMA.md",
                "schema.json",
                "input.json",
                "media",
                "check",
            }
            scratch.parent.mkdir()
            scratch.write_text("[]")
        else:
            assert (work / "annotation.json").is_file()
            assert scratch.read_text() == "[]"
            assert "Reuse that work" in prompt
        assert "exec" in argv
        assert argv[argv.index("-m") + 1] == "gpt-6.2-sol"
        assert 'model_reasoning_effort="max"' in argv
        assert Path(argv[argv.index("-C") + 1]) == Path(".")
        assert "--ignore-user-config" in argv
        assert "project_doc_max_bytes=0" in argv
        assert 'project_root_markers=[".match-annotation-root"]' in argv
        assert "./check" in prompt
        inputs = json.loads((work / "input.json").read_bytes())
        assert set(inputs) == {
            "clip",
            "fps",
            "num_frames",
            "width",
            "height",
            "cameras",
            "players_per_side",
        }
        assert inputs["clip"] == name
        assert inputs["num_frames"] == 3
        assert inputs["cameras"] == {
            camera: f"media/{camera}.mp4" for camera in CAMERAS
        }
        for camera in CAMERAS:
            assert dual_sha256(work / inputs["cameras"][camera]) == dual_sha256(
                working.clip_video(name, camera)
            )
        schema = json.loads((work / "schema.json").read_bytes())
        assert len(schema["$defs"]["Event"]["properties"]["subtype"]["enum"]) == 13

        estimate = _estimate()
        estimate["reference_camera"] = "cam2"
        for camera in oriented:
            for frame in (0, 1):
                pixel, valid = camera.project(np.array([0.4 + frame, 1.1 + frame, 1.3]))
                assert valid
                estimate["ball"][camera.camera_id][frame]["xy"] = pixel.tolist()
        if name == CLIP and state["interrupt"]:
            estimate["point_outcome"]["serve_attempts"][0]["source_event_id"] = "net"
        if name == CLIPS[1] and attempts[name] == 1:
            estimate["ball"]["cam2"][2]["frame"] = 1
        candidate = work / "annotation.json"
        candidate.write_text(json.dumps(estimate))
        if name == CLIPS[2]:
            check = subprocess.run(
                ["./check"],
                cwd=work,
                capture_output=True,
                text=True,
                timeout=30,
                env={
                    **os.environ,
                    "PATH": f"{Path(sys.executable).parent}:{os.defpath}",
                    "PYTHONPATH": "",
                    "TENNIS_MATCH_CHECK_DIR": str(check_directory),
                },
                check=False,
            )
            assert check.returncode == 0, check.stderr
        log.write_text(
            '{"type":"turn.completed","usage":{"input_tokens":9,"output_tokens":2}}\n'
        )
        detail.update(
            exit_code=0, usage={"input_tokens": 9, "output_tokens": 2}, seconds=0.1
        )

    monkeypatch.setattr(ai_annotation, "_invoke", codex)
    monkeypatch.setattr(ai_annotation, "_require_command_sandbox", lambda *_: None)

    def link(layout, clips, _runtime, _code, clip_stages) -> StageResult:
        assert not active
        calls.append("link_identities")
        assert all(layout.ball_events_json(name).exists() for name in CLIPS)
        if state["interrupt_linking"]:
            root = layout.clip_scene_dir(CLIP)
            for name in (
                "components/old/descriptor.json",
                "configs/old.yaml",
                "exports/old.npz",
                ".scene.lock",
            ):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"prior generation")
            raise RuntimeError("fixture interrupted linking")
        config = PlayerIdentityLinkingConfig.preset("match_default")
        appearance = ClipAppearance(
            np.array([0, 1], np.int32),
            CAMERAS,
            CLIP_CACHED,
            "b" * 64,
            np.broadcast_to(np.eye(2)[:, None, None], (2, 3, 1, 2)).copy(),
            np.ones((2, 3, 1), bool),
            np.ones(2),
        )
        tracking = {}
        descriptors = []
        for index, clip in enumerate(clips):
            key = clip.media.source.clip_id
            store = StoreReader(clip.inputs.scene_dir / "scene.json")
            tracking[key] = store.references["multiview_tracking"]["sha256"]
            descriptors.append(ClipDescriptors(key, float(index), appearance))
        result = link_players(descriptors, config, identity_scope=layout.match_id)
        files, digests = publish_tracked_video(
            layout.player_identity_store,
            clips,
            result,
            config,
            tracking=tracking,
            evidence=dict.fromkeys(tracking, {"fixture": "appearance"}),
            code="a" * 64,
            pipeline_yaml="device: cpu\n",
            for_each_clip=partial(clip_stages.map, "player_identity/export"),
        )
        return StageResult(files, digests=digests)

    monkeypatch.setattr(command, "link_identities", link)
    args = [
        str(source.root),
        "--output",
        str(output.root),
        "--players-per-side",
        "1",
        "--codex-binary",
        "true",
        "--export-encoder",
        "cpu",
    ]

    assert command.main([*args, "--clip", CLIPS[0], "--clip", CLIPS[1]]) == 1
    assert "Shared court fitting requires at least 3 clips" in caplog.text
    assert not output.root.exists()
    assert command.main(args) == 1
    ledger = workspace / "progress.json"
    stages = json.loads(ledger.read_text())["stages"]
    failed = stages[f"ai_annotation/{CLIP}"]
    assert failed["status"] == "failed"
    assert "serve events" in failed["reason"]
    assert failed["details"]["attempts"] == 2
    assert (workspace / "ai_annotation" / CLIP / "annotation.json").is_file()
    assert not working.ball_positions_json(CLIP).exists()
    assert stages[f"ai_annotation/{CLIPS[1]}"]["details"]["attempts"] == 2
    assert stages[f"ai_annotation/{CLIPS[2]}"]["details"]["attempts"] == 1
    assert all(
        stages[f"ai_annotation/{name}"]["status"] == "complete" for name in CLIPS[1:]
    )
    # The failed clip stops the build before the first stage that needs all balls.
    # Each clip of the people and bodies went to a process of its own.
    assert calls == ["seed_courts", "build_court", *(["observe"] * len(CLIPS))]
    assert not working.ball_events_json(CLIPS[1]).exists()
    assert not output.manifest_json.exists()
    state["interrupt"] = False
    # Another number of processes continues the same build.
    assert command.main([*args, "--gpu-processes", "5"]) == 1
    camera = CAMERAS[0]
    assert reserved == ["court_seeds", "observations", "tracked_scenes"]
    assert shared_by == [3, 3, 5]
    tracked = json.loads(ledger.read_text())["stages"]["tracked_scenes"]["files"]
    assert {Path(path).name for path in tracked} >= {"scene.json", "scene.npz"}
    assert not [path for path in tracked if ".writing-" in path]
    seed_path = workspace / "court" / f"{camera}.json"
    manifest = json.loads(seed_path.read_text())
    clip_ids = tuple(output.clip_id(name) for name in CLIPS)
    seeds = read_frozen_candidates(
        seed_path,
        sha256=dual_sha256(seed_path),
        dataset_id=output.match_id,
        video_id=output.match_id,
        camera_id=camera,
        size_wh=(64, 48),
        clip_ids=clip_ids,
    )
    assert tuple(seed.clip_id for seed in seeds) == clip_ids
    assert all(not seed.model_accepted for seed in seeds)
    assert sum(row["matrix"] is None for row in manifest["candidates"]) == len(CLIPS)
    np.testing.assert_array_equal(seeds[0].matrix, [[1, 0, 11], [0, 1, 7], [0, 0, 1]])
    media = working.clip_video(CLIP, camera)
    rgb = read_video_frame(media, 0).frame[..., ::-1]
    assert manifest["provenance"]["source_frames"][f"{clip_ids[0]}/0"] == {
        "media_sha256": dual_sha256(media),
        "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
    }
    assert (
        json.loads(ledger.read_text())["stages"]["player_identity"]["reason"]
        == "fixture interrupted linking"
    )
    assert not output.root.exists()
    state["interrupt_linking"] = False
    assert command.main(args) == 0
    assert verify_match_manifest(output.root)["clips"] == len(CLIPS)
    assert (working.clip_scene_dir(CLIP) / "components/old/descriptor.json").is_file()
    assert not (output.clip_scene_dir(CLIP) / "components/old").exists()
    assert not (output.clip_scene_dir(CLIP) / "configs/old.yaml").exists()
    published = json.loads(output.camera_clock_json.read_text())
    assert (published["status"], published["report"]["used_clips"]) == (
        "insufficient_data",
        0,
    )
    assert not (output.clip_scene_dir(CLIP) / "exports/old.npz").exists()
    assert not list(output.root.rglob("*.lock"))
    assert "upstream_scenes" not in json.loads(ledger.read_text())["stages"]
    sides = json.loads((output.shared_scene_dir / "court_side.json").read_bytes())
    assert list(sides["clips"]) == [output.clip_id(name) for name in CLIPS]
    for name in CLIPS:
        store = StoreReader(output.clip_scene_dir(name) / "scene.json")
        pins = store.descriptor("multiview_scene_inputs")["identity"]["pins"]
        assert sides["clips"][output.clip_id(name)] == {
            "decision": store.descriptor("multiview_pose")["provenance"]["court_side"],
            "alignment": pins["alignment"],
        }
        assert not (
            working.clip_scene_dir(name) / "components" / "ball_detection"
        ).exists()
        assert not any(
            node.startswith(
                (
                    "person_tracking/",
                    "player_selection/",
                    "ball_detection/",
                    "ball_points/",
                )
            )
            or node in {"player_association", "camera_alignment"}
            for node in store.references
        )
        scene = store.descriptor("scene_assembly")["payload"]["metadata"]
        assert scene["track_ids"] == [0, 1]
        # Three short clips cannot confirm a clock. Both users record the reason.
        clock = scene["external_ball"]["camera_clock"]
        assert clock["status"] == "insufficient_data"
        assert (
            store.descriptor("multiview_pose")["provenance"]["camera_clock"] == clock
        )
        assert (
            scene["external_ball"]["camera_geometry"]
            == store.references["external_ball_camera_geometry"]
        )
        positions_sha = dual_sha256(output.ball_positions_json(name))
        assert scene["external_ball"]["input_sha256"] == positions_sha
        assert (
            scene["external_ball"]["geometry_provenance"]["ball_positions_sha256"]
            == positions_sha
        )
        assert scene["external_ball"]["annotation"] == {
            "model": "gpt-6.2-sol",
            "effort": "max",
        }
        assert (
            store.descriptor("ball_triangulation")["dependencies"]["positions"]
            == store.references["external_ball_positions"]
        )
    assert command.main(args) == 0
    adopted, *_ = read_annotated_match(output.root, verify_exports=True).clips
    assert [(event.source_event_id, event.frame) for event in adopted.events] == [
        ("serve", 0),
        ("net", 2),
    ]
    assert adopted.clip.fps == 30000 / 1001
    assert calls == [
        "seed_courts",
        "build_court",
        *(["observe"] * len(CLIPS)),
        "build_court_side",
        *(["prepare_geometry"] * len(CLIPS)),
        "build_camera_clock",
        *(["candidates_and_tracks"] * len(CLIPS)),
        *(["triangulate"] * len(CLIPS)),
        *(["build_tracked_scenes"] * len(CLIPS)),
        *(["adopt_tracked_scene"] * len(CLIPS)),
        *(["publish_events"] * len(CLIPS)),
        "record_court_sides",
        "link_identities",
        "link_identities",
    ]
    estimate = read_event_annotation(output.ball_events_json(CLIP))
    assert estimate.point_outcome.terminal_cause == "net_error"
    assert estimate.point_outcome.serve_attempts[0]["serve_number"] == 1
    assert estimate.point_outcome.serve_attempts[0]["replay_index"] == 0
    assert estimate.coverage().tolist() == [True, False, True]
    assert estimate.point_outcome.winner_team == "B"
    assert estimate.point_outcome.winner_consistency == "consistent"
    assert estimate.point_outcome.winner_side == 1
    assert estimate.point_outcome.deciding_contact_side == -1
    assert estimate.point_outcome.model_extra["annotation"] == {
        "model": "gpt-6.2-sol",
        "effort": "max",
    }
    assert (
        read_event_annotation(
            output.ball_events_json(CLIPS[1])
        ).point_outcome.winner_team
        is None
    )
    ball = MatchBallPositions.model_validate_json(
        output.ball_positions_json(CLIP).read_bytes()
    )
    np.testing.assert_allclose(
        ball.cameras["cam2"].frames[0].xy,
        oriented[2].project(np.array([0.4, 1.1, 1.3]))[0],
    )
    assert ball.cameras["cam2"].frames[0].pts is None
    assert ball.metadata["annotation"] == {"model": "gpt-6.2-sol", "effort": "max"}
    completed = json.loads(ledger.read_text())["stages"][f"ai_annotation/{CLIP}"][
        "details"
    ]
    assert completed["usage"]["input_tokens"] == 27
    assert completed["attempts"] == 3
    assert (completed["model"], completed["effort"]) == ("gpt-6.2-sol", "max")
    assert completed["command_network"]["access"] == "disabled"
    assert completed["log_audit"]["external_acquisition_commands"] == 0
    assert completed["log_audit"]["detector_commands"] == 0
    receipt = json.loads(
        (workspace / "ai_annotation" / f"{CLIP}.receipt.json").read_bytes()
    )
    assert receipt["details"] == completed
    assert not (workspace / "ai_annotation" / CLIP).exists()
    assert not source.clips_dir.exists()
    assert {
        p.relative_to(source.root): p.read_bytes()
        for p in source.root.rglob("*")
        if p.is_file()
    } == original
    assert command.main([*args, "--export-crf", "18"]) == 1
    assert command.main([*args, "--export-encoder", "gpu"]) == 1
    assert command.main([*args, "--annotation-model", "gpt-6.1-sol"]) == 1
    assert "Match build inputs or settings changed" in caplog.text

    statistics = tmp_path / "statistics"
    analytics_args = [
        *args,
        "--statistics-output",
        str(statistics),
        "--statistics-database",
        "cleanup",
        "--strict",
        "--review-port",
        "0",
    ]
    analytics_calls = []
    stage_events = []
    monkeypatch.setattr(
        command,
        "announce_stage",
        lambda name, *args, **kw: stage_events.append((name, kw)),
    )
    work_review = working.point_outcome_review_json
    before_review = work_review.read_bytes()
    assert work_review.samefile(output.point_outcome_review_json)

    def downstream(
        match, path, *, mode, choice, database_lifetime, review_port, on_review_wait
    ):
        assert not active
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
        assert (match, path, mode, choice, database_lifetime, review_port) == (
            output.root,
            statistics,
            "reviewed_sequence",
            PolicyChoice("strict"),
            "cleanup",
            0,
        )
        inventory = read_match_inventory(match)
        inventory.verify_file(output.point_outcome_review_json)
        # Run the real observation builders used by annotated sequence ingestion.
        inputs = AnalyticsInputs.read(match)
        identity = inputs.identity("match_default")
        observed = observe_match(
            inputs, identity, boundaries="observed", opening="unknown"
        )
        assert observed.match.setup.discipline == "singles"
        for roster_only in (False, True):
            players = build_observations(
                inputs, identity, opening_a_end=1, roster_only=roster_only
            )
            assert [row["clip_id"] for row in players["points"]] == [
                output.clip_id(name) for name in CLIPS
            ]
            assert len(players["identity"]["registry_ids"]) == 2
        review = read_match_point_outcomes(output)
        analytics_calls.append(inventory.reconstruction_checksums_sha256)
        if not review.review.rounds:
            on_review_wait(True)
            clip_id = output.clip_id(CLIP)
            write_json_atomic(
                output.point_outcome_review_json,
                {
                    **review.review.model_dump(mode="json"),
                    "rounds": [
                        {
                            "date": "2026-12-09",
                            "reviewer": {"kind": "human", "role": "human"},
                            "points": [
                                {
                                    "clip_name": CLIP,
                                    "input_sha256": review_input_sha256(
                                        review.drafts[clip_id],
                                        review.annotation_digests()[clip_id],
                                    ),
                                    "provenance": "human_reviewed",
                                    "changes": {},
                                    "reviewed": None,
                                    "note": None,
                                }
                            ],
                        }
                    ],
                },
            )
            on_review_wait(False)
            register_point_review(inventory)
        return {"status": "complete"}

    monkeypatch.setattr(command, "build_match_analytics", downstream)
    original_inventory = read_match_inventory(output.root)
    assert command.main(analytics_args) == 0
    assert (
        json.loads(capsys.readouterr().out.splitlines()[-1])["analytics"]["status"]
        == "complete"
    )
    assert stage_events[-3:] == [
        ("analytics", {}),
        ("point-outcome-review", {"timeout_factor": None}),
        ("analytics", {}),
    ]
    assert not output.point_outcome_review_json.samefile(work_review)
    assert work_review.read_bytes() == before_review

    assert command.main(analytics_args) == 0
    resumed = capsys.readouterr().out.splitlines()
    assert "manifest: reused" in resumed
    assert json.loads(resumed[-1])["analytics"]["status"] == "complete"
    current = read_match_inventory(output.root)
    assert current.manifest_sha256 == original_inventory.manifest_sha256
    assert current.checksums_sha256 != original_inventory.checksums_sha256
    assert analytics_calls == [original_inventory.reconstruction_checksums_sha256] * 2
    assert reserved == ["court_seeds", "observations", "tracked_scenes"]

    changed_count = analytics_args.copy()
    changed_count[changed_count.index("--players-per-side") + 1] = "2"
    caplog.clear()
    assert command.main(changed_count) == 1
    assert "Match build inputs or settings changed. Choose a new output." in caplog.text
    assert "manifest: reused" not in capsys.readouterr().out
    assert len(analytics_calls) == 2

    synced_media = output.clip_video(CLIP, "cam2")
    original_media = synced_media.read_bytes()
    synced_media.write_bytes(b"changed")
    try:
        assert command.main(analytics_args) == 1
    finally:
        synced_media.write_bytes(original_media)
    assert len(analytics_calls) == 2
    assert attempts == {CLIP: 3, CLIPS[1]: 2, CLIPS[2]: 1}


def test_match_observation_plan_has_no_ball_detector(tmp_path, monkeypatch):
    from src.tennis_scene.pipeline.runtime.model_resources import (
        clip_tensorrt,
        gvhmr_tensorrt,
        hmr2_tensorrt,
        rfdetr_tensorrt,
        rtmpose_tensorrt,
    )
    from src.utils.models.tensorrt_artifacts import EngineEnvironment
    from tests.integration.tennis_scene.test_tensorrt_model_identity import _make_bundle

    cfg = command.pipeline_config(tmp_path, tmp_path)
    cfg.paths.checkpoint_root = str(tmp_path / "ckpt")
    cfg.paths.external_asset_root = str(tmp_path / "third_party")
    runtime = pipeline_configuration.PipelineRuntimeConfig.from_config(
        cfg, bind_inputs=False, bind_ball_detection=False
    )
    checkpoints = assets.enabled_model_assets(runtime)
    assert "ball" not in checkpoints
    materialize_assets(checkpoints.values(), tmp_path, court=runtime.court_kp)
    monkeypatch.setattr("src.tennis_scene.pipeline.runtime.model_resources.require_people_checkpoint", lambda *_: None)
    environment = EngineEnvironment(tensorrt_version="10.14.1", device_name="test GPU", compute_capability=(12, 0))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    people = runtime.people
    _make_bundle(rfdetr_tensorrt(people, 1), people.detector_runtime.engines[0], environment)
    _make_bundle(rtmpose_tensorrt(people), people.pose_runtime.engines[0], environment, max_batch=8)
    _make_bundle(clip_tensorrt(runtime.tracking_encoder_weights),
                 people.runtime.clip_reid.backend.engines[0], environment, max_batch=16)
    _make_bundle(hmr2_tensorrt(people), people.runtime.hmr2.backend.engines[0], environment, max_batch=16)
    _make_bundle(gvhmr_tensorrt(people), people.runtime.gvhmr.backend.engines[0], environment)

    identity = command.match_model_identity(runtime)
    assert "ball" not in identity["checkpoints"]
    for stage, alias in (
        ("person_detection", "detector"), ("person_pose_features", "pose"),
        ("person_appearance_features", "encoder"), ("hmr2_features", "features"), ("gvhmr", "mesh"),
    ):
        model = identity["models"][stage][alias]
        assert model["dtype"] == "float16"
        assert model["settings"]["engines"][0]["environment"]["device_name"] == "test GPU"
        assert model["assets"]["engine_0/engine.plan"]["sha256"] == hashlib.sha256(b"test plan").hexdigest()

    # Longer clips change GVHMR alone, in the preflight and in the stage on the GPU.
    longer = command.pipeline_config(tmp_path, tmp_path, max_sampled_frames=3072)
    longer.paths = cfg.paths
    long_runtime = pipeline_configuration.PipelineRuntimeConfig.from_config(
        longer, bind_inputs=False, bind_ball_detection=False
    )
    long_identity = command.match_model_identity(long_runtime)
    mesh = long_identity["models"].pop("gvhmr")["mesh"]
    assert mesh["dtype"] == "float32"
    assert "engines" not in mesh["settings"]
    assert not [name for name in mesh["assets"] if name.startswith("engine")]
    del identity["models"]["gvhmr"]
    assert long_identity == identity
    for saved, limit, precision in ((cfg, 2048, "fp16"), (longer, 3072, "fp32")):
        body = MultiviewSceneConfig.from_batch_yaml(OmegaConf.to_yaml(saved, resolve=True))
        assert body.sampling_max_frames == limit
        assert body.people.runtime.gvhmr.backend.precision == precision
        assert len(body.people.runtime.gvhmr.backend.engines) == (precision == "fp16")
    assert (runtime.sampling_max_frames, long_runtime.sampling_max_frames) == (2048, 3072)
    with pytest.raises(ValueError, match="must exceed the standard limit of 2048"):
        command.pipeline_config(tmp_path, tmp_path, max_sampled_frames=2048)

    source = observed_inputs(cameras(), [[person()[None]]] * 3).source
    clip: Any = SimpleNamespace(
        inputs=SimpleNamespace(scene_dir=tmp_path / "scene"),
        media=SimpleNamespace(source=source),
    )

    events: list[str] = []
    court: Any = SimpleNamespace(
        manifest={"cameras": dict.fromkeys(CAMERAS, "a" * 64)},
        check_source=_accept,
        verify=lambda: events.append("verify the court"),
    )
    runtime = replace(
        runtime,
        video_court=VideoArtifactConfig(
            "load", tmp_path / "court", "match_001", "match_001", None, None, "a" * 64, False
        ),
    )

    def check_plan(plan, *, batching):
        assert batching.enabled and batching.max_sources >= len(CAMERAS)
        assert (batching.sizes.dino, batching.sizes.vitpose, batching.sizes.clip) == (1, 8, 16)
        expected = {
            "court_calibration",
            *(
                f"{family}/{camera}"
                for camera in CAMERAS
                for family in (
                    "court_detection",
                    "person_detection",
                    "person_pose_features",
                    "person_appearance_features",
                )
            ),
        }
        assert {name for _, name in plan.required} == expected
        assert {name for _, name in plan.nodes} == expected
        return SimpleNamespace(plan=plan, run=lambda: events.append("run the models"))

    monkeypatch.setattr(geometry_stage, "PlanExecutor", check_plan)
    geometry_stage.observe((clip,), runtime, court, "fixture-code")
    assert events == ["run the models", "verify the court"]


@pytest.mark.parametrize(
    "option", ["--annotation-parallel", "--clip-workers", "--gpu-processes"]
)
def test_a_build_needs_at_least_one_worker_of_each_kind(tmp_path, capsys, option):
    source, output = tmp_path / "missing" / "match_001", tmp_path / "match_001"
    with pytest.raises(SystemExit) as rejected:
        command.main(
            [str(source), "--output", str(output), "--players-per-side", "1"]
            + [option, "0"]
        )
    assert rejected.value.code == 2
    assert "--gpu-processes must be positive" in capsys.readouterr().err


@pytest.mark.parametrize("model", ["unknown-model", "gpt-6.1-tera", "gpt-6.1-terra"])
def test_unknown_annotation_model_is_rejected_before_opening_inputs(
    tmp_path, capsys, model
):
    with pytest.raises(SystemExit) as rejected:
        command.main(
            [
                str(tmp_path / "missing-source" / "match_001"),
                "--output",
                str(tmp_path / "match_001"),
                "--players-per-side",
                "1",
                "--annotation-model",
                model,
            ]
        )
    assert rejected.value.code == 2
    assert "argument --annotation-model: invalid choice" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_statistics_wait_for_human_inputs_before_gpu_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("TENNIS_RUN_ID", raising=False)
    source = MatchLayout(tmp_path / "match_001")
    source.root.mkdir()
    output = tmp_path / "reconstruction" / source.match_id
    argv = [
        str(source.root),
        "--output",
        str(output),
        "--players-per-side",
        "1",
        "--statistics-output",
        str(tmp_path / "statistics"),
        "--statistics-database",
        "cleanup",
    ]
    receipt = output.parent / ".match_001-build" / "human-inputs.json"
    assert command.main(argv) == 3
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "waiting_for_input"
    for path in source.annotation_files:
        assert source.relative(path) in result["reason"]
    assert json.loads(receipt.read_bytes()) == result

    _source(source)
    assert command.main(argv) == 3
    result = json.loads(capsys.readouterr().out)
    assert result["reason"] == "Human scores are missing for: clip_001, clip_002"
    assert json.loads(receipt.read_bytes()) == result
    assert not output.exists()


def test_cpu_stage_fails_when_it_attempts_a_cuda_allocation(tmp_path: Path) -> None:
    source = tmp_path / "input" / "match_001"
    source.mkdir(parents=True)
    output = tmp_path / "output" / "match_001"
    code = """
import os
import sys
from pathlib import Path
from src.tennis_scene.match_pipeline import __main__ as command
from src.tennis_scene.match_pipeline.progress import MatchProgress

def run_cpu_stage(args, **kwargs):
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    import torch
    root = Path(args.output).parent
    state = MatchProgress(root / 'progress.json', root, {})
    state.run('cpu_probe', lambda: torch.empty(1, device='cuda'))

command._run = run_cpu_stage
raise SystemExit(command.main(sys.argv[1:]))
"""
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
    environment.pop("TENNIS_RUN_ID", None)
    environment.pop("TENNIS_GPU_RESOURCE", None)
    completed = subprocess.run(
        [sys.executable, "-c", code, str(source), "--output", str(output), "--players-per-side", "1"],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,  # Loading the command takes most of it on a busy machine.
        check=False,
    )
    assert completed.returncode == 1, completed.stderr
    stage = json.loads((output.parent / "progress.json").read_bytes())["stages"]["cpu_probe"]
    assert stage["status"] == "failed"
    assert "CUDA" in stage["reason"]


@pytest.mark.parametrize("edited", [False, True], ids=["identical", "edited"])
def test_resume_after_saving_match_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edited: bool
) -> None:
    source, output = (
        MatchLayout(tmp_path / name / "match_001") for name in ("source", "output")
    )
    _source(source)
    output.root.mkdir(parents=True)
    project, files = input_stage.input_snapshot(source, None)
    path = tmp_path / "progress.json"
    identity = {"inputs": files}
    state = MatchProgress(path, tmp_path, identity)

    def prepare() -> StageResult:
        result: StageResult = input_stage.prepare_inputs(source, output, project, files)
        return result

    def interrupt_after_save(*args, **kwargs):
        save_annotation(*args, **kwargs)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(input_stage, "save_annotation", interrupt_after_save)
        with pytest.raises(KeyboardInterrupt):
            state.run("match_inputs", prepare)
    assert not state.complete("match_inputs")
    if edited:
        document = json.loads(output.match_json.read_bytes())
        write_json_atomic(output.match_json, {**document, "venue": "Edited"})
    saved = {path: path.read_bytes() for path in output.annotation_files}
    state = MatchProgress(path, tmp_path, identity)
    if edited:
        with pytest.raises(StaleAnnotationError):
            state.run("match_inputs", prepare)
    else:
        state.run("match_inputs", prepare)
        assert state.complete("match_inputs")
        assert output.evaluation_splits_json.is_file()
        MatchProgress(path, tmp_path, identity).run(
            "match_inputs", lambda: pytest.fail("the saved inputs were not reused")
        )
    assert {path: path.read_bytes() for path in output.annotation_files} == saved


def test_the_calibration_of_a_match_is_a_registered_input(tmp_path: Path) -> None:
    source, output = (
        MatchLayout(tmp_path / name / "match_001") for name in ("source", "output")
    )
    _source(source)
    _, without = input_stage.input_snapshot(source, None)
    # The build only registers and copies the file. Its reader checks the contents.
    source.camera_calibration_json.write_text('{"cameras": "measured"}')
    project, files = input_stage.input_snapshot(source, None)
    assert files.keys() - without.keys() == {"camera_calibration.json"}
    result = input_stage.prepare_inputs(source, output, project, files)
    assert output.camera_calibration_json in result.files
    assert (
        output.camera_calibration_json.read_bytes()
        == source.camera_calibration_json.read_bytes()
    )
    source.camera_calibration_json.write_text('{"cameras": "measured again"}')
    output.camera_calibration_json.unlink()
    with pytest.raises(ValueError, match="differs from its registered checksum"):
        input_stage.prepare_inputs(source, output, project, files)


@pytest.mark.parametrize(
    "changed,message",
    [
        ("source", "differs from its registered checksum"),
        ("copy", "Copied match input changed"),
    ],
)
def test_copied_recording_must_be_the_registered_one(
    tmp_path: Path, changed: str, message: str
) -> None:
    source, output = (
        MatchLayout(tmp_path / name / "match_001") for name in ("source", "output")
    )
    _source(source)
    project, files = input_stage.input_snapshot(source, None)
    match = source if changed == "source" else output
    path = match.raw_video(CAMERAS[1])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"another recording")
    with pytest.raises(ValueError, match=f"{message}.*{path.name}"):
        input_stage.prepare_inputs(source, output, project, files)
    assert output.raw_video(CAMERAS[1]).exists() == (changed == "copy")
    assert not output.match_json.exists()


@pytest.mark.system_deps
def test_review_video_contains_all_five_synchronized_views(tmp_path: Path) -> None:
    layout = MatchLayout(tmp_path / "match_001")
    clip_id = layout.clip_id(CLIP)
    write_clip_metadata(layout.root, clip_id, frames=3, cameras=5, width=32, height=24)
    camera_ids = tuple(f"cam{index}" for index in range(5))
    hashes = {}
    for index, camera in enumerate(camera_ids):
        path = layout.clip_video(CLIP, camera)
        path.parent.mkdir(exist_ok=True)
        with VideoWriter(path, fps=30) as writer:
            for frame in range(3):
                writer.write_frame(
                    np.full((24, 32, 3), 30 * (index + 1) + 15 * frame, np.uint8)
                )
        hashes[camera] = dual_sha256(path)
    write_json_atomic(
        layout.ball_events_json(CLIP),
        {
            "schema_version": 1,
            "clip_id": clip_id,
            "created_by": "fixture",
            "fps": 30.0,
            "num_frames": 3,
            "media_sha256": hashes,
            "player_hint_camera": None,
            "events": [],
            "excluded_events": [],
            "unlabelable": [],
            "point_outcome": {
                "created_by": "fixture",
                "protocol": "test",
                "terminal_cause": "unknown",
                "undetermined_reason": "Occluded",
                "cause_detail": None,
                "terminal_event_id": None,
                "terminal_frame": None,
                "terminal_time_s": None,
                "deciding_contact_event_id": None,
                "deciding_contact_side": None,
                "winner_side": None,
                "winner_team": None,
                "confidence": "low",
                "rationale": "Fixture",
                "serve_attempts": [],
                "evidence": {"cameras": [], "frames": [1]},
            },
        },
    )
    write_json_atomic(
        layout.point_outcome_review_json,
        {
            "schema_version": 1,
            "created_by": "human",
            "match_id": layout.match_id,
            "rounds": [],
        },
    )

    outcome = read_match_point_outcomes(layout)
    timeline = ClipTimeline(clip_id, 3, 30.0, frozenset(camera_ids), None, None, ())
    page = prepare_review(layout, outcome, tmp_path, (CLIP,), {clip_id: timeline})
    assert "レビューを保存" in page
    video = tmp_path / f"{CLIP}.mp4"
    frame = read_video_frame(video, 1)
    assert frame.original_size == (3840, 1440)
    # Camera i fills the tile the page draws for it; the sixth slot stays black.
    positions = [(360, 640), (360, 1920), (360, 3200), (1080, 640), (1080, 1920), (1080, 3200)]
    np.testing.assert_allclose(
        [float(frame.frame[y, x, 0]) for y, x in positions],
        [45, 75, 105, 135, 165, 0],
        atol=3,
    )
    found = re.search(r'<script id="review-data" type="application/json">(.*?)</script>', page)
    assert found is not None
    (row,) = json.loads(found[1])["rows"]
    assert row["video"]["tiles"]["cam4"] == [1280, 720, 1280, 720]


def test_stage_deadline_records_timed_out_worker(tmp_path: Path) -> None:
    worker = (
        "from pathlib import Path; from sys import argv; from time import sleep; "
        "from src.tennis_scene.match_pipeline.deadline import announce_stage; "
        "announce_stage('shared_court', Path(argv[1])); sleep(30)"
    )
    assert supervise([sys.executable, "-c", worker, str(tmp_path)], 2.0) == 124
    (receipt,) = (tmp_path / "timeouts").glob("*.json")
    record = json.loads(receipt.read_bytes())
    assert record["stage"] == "shared_court"
    assert record["status"] == "failed"
    assert record["error_type"] == "StageTimeout"
    assert "2-second deadline" in record["reason"]


def test_stage_deadline_restarts_after_the_human_review_wait(tmp_path: Path) -> None:
    worker = (
        "from pathlib import Path; from sys import argv; from time import sleep; "
        "from src.tennis_scene.match_pipeline.deadline import announce_stage; "
        "announce_stage('point-outcome-review', Path(argv[1]), timeout_factor=None); "
        "sleep(2.2); announce_stage('analytics'); sleep(30)"
    )
    assert supervise([sys.executable, "-c", worker, str(tmp_path)], limit=2) == 124
    (receipt,) = (tmp_path / "timeouts").glob("*.json")
    assert json.loads(receipt.read_text())["stage"] == "analytics"


def test_each_thread_keeps_its_own_stage_deadline(tmp_path: Path) -> None:
    worker = """
from pathlib import Path
from sys import argv
from threading import Thread
from time import sleep
from src.tennis_scene.match_pipeline.deadline import announce_stage

def annotate(name, *, ends):
    announce_stage(name, Path(argv[1]))
    if ends:
        announce_stage(name, timeout_factor=None)
    else:
        sleep(30)

finished = Thread(target=annotate, args=("ai_annotation/clip_000",), kwargs={"ends": True})
finished.start()
finished.join()
Thread(target=annotate, args=("ai_annotation/clip_001",), kwargs={"ends": False}).start()
announce_stage("observations", timeout_factor=None)
sleep(30)
"""
    assert supervise([sys.executable, "-c", worker, str(tmp_path)], limit=2) == 124
    (receipt,) = (tmp_path / "timeouts").glob("*.json")
    assert json.loads(receipt.read_text())["stage"] == "ai_annotation/clip_001"


def test_annotation_process_and_tools_cannot_read_host_artifacts(tmp_path, monkeypatch):
    build = tmp_path / "reconstruction/.match_001-build"
    work = build / "ai_annotation" / CLIP
    work.mkdir(parents=True)
    (work / "media").mkdir()
    (work / "media/cam0.mp4").write_bytes(b"synchronized video")
    forbidden = [
        tmp_path / "data/scene/ball_positions.npy",
        tmp_path / "ckpt/ball_detector.pt",
        build / "ai_annotation/clip_001/annotation.json",
        build / "working/match_001/human_annotation/score.json",
    ]
    for path in forbidden:
        path.parent.mkdir(parents=True)
        path.write_bytes(b"private input")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "host-codex"))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    facts = ai_annotation.ClipFacts(
        clip=CLIP,
        fps=30.0,
        num_frames=3,
        width=64,
        height=48,
        cameras={camera: f"media/{camera}.mp4" for camera in CAMERAS},
        players_per_side=1,
    )
    for name, raw in ai_annotation._workspace_inputs(facts).items():
        (work / name).write_bytes(raw)
    (work / "check").chmod(0o700)
    (work / "annotation.json").write_text(json.dumps(_estimate()))
    worker = """
import json
import os
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep

assert Path("media/cam0.mp4").read_bytes() == b"synchronized video"
assert "PYTHONPATH" not in os.environ
for name in sys.argv[1:]:
    try:
        Path(name).read_bytes()
    except PermissionError:
        pass
    else:
        raise AssertionError("annotation CLI read an original artifact")
    tool = subprocess.run(["cat", name], capture_output=True, check=False)
    assert tool.returncode != 0 and not tool.stdout
Path("tmp/external.npy").symlink_to(sys.argv[1])
assert subprocess.run(["cat", "tmp/external.npy"], capture_output=True).returncode != 0
assert subprocess.run(["./check"], capture_output=True).returncode == 0
candidate = Path("annotation.json")
invalid = json.loads(candidate.read_bytes())
invalid["point_outcome"]["serve_attempts"][0]["source_event_id"] = "net"
candidate.write_text(json.dumps(invalid))
check = subprocess.run(["./check"], capture_output=True)
assert check.returncode == 1 and b"serve events" in check.stderr
exchange = Path(os.environ["TENNIS_MATCH_CHECK_DIR"])
key = "a" * 32
(exchange / (key + ".request")).symlink_to(sys.argv[1])
response = exchange / (key + ".response")
deadline = monotonic() + 2
while not response.exists() and monotonic() < deadline:
    sleep(0.05)
reply = json.loads(response.read_bytes())
assert isinstance(reply, str) and "private input" not in reply
print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 9}}))
"""
    detail: dict = {}
    with ai_annotation.annotation_check(
        work, lambda raw: ai_annotation._validate_annotation(raw, facts)
    ) as check_directory:
        ai_annotation._invoke(
            [sys.executable, "-c", worker, *map(str, forbidden)],
            work,
            "Annotate",
            tmp_path / "events.jsonl",
            tmp_path / "stderr",
            detail,
            5,
            check_directory=check_directory,
        )
    assert detail["usage"] == {"input_tokens": 9}


def test_annotation_commands_have_no_network_but_can_write_and_check(
    tmp_path: Path,
) -> None:
    binary = shutil.which("codex")
    if binary is None:
        pytest.skip("The real command sandbox requires the Codex CLI")
    assert binary is not None
    ai_annotation._require_command_sandbox(binary, tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    check = work / "check"
    check.write_bytes(ai_annotation.CHECK)
    check.chmod(0o700)

    def validate(candidate: bytes) -> None:
        assert candidate == b"synthetic candidate"

    worker = """
import socket
import subprocess
import sys
from pathlib import Path

try:
    with socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=1):
        pass
except PermissionError:
    print("IP connection denied")
else:
    raise AssertionError("A sandboxed command connected to the listener")
Path("annotation.json").write_bytes(b"synthetic candidate")
subprocess.run(["./check"], check=True)
"""
    with (
        socket.socket() as listener,
        ai_annotation.annotation_check(work, validate) as check_directory,
    ):
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        host, port = listener.getsockname()
        # Establish that the endpoint can be reached outside the command sandbox.
        with socket.create_connection((host, port), timeout=1):
            connection, _ = listener.accept()
            connection.close()
        result = subprocess.run(
            ai_annotation._private_worker_args(
                work,
                ai_annotation._sandbox_command(
                    binary, [sys.executable, "-I", "-c", worker, str(port)]
                ),
            ),
            cwd=work,
            env={
                "HOME": str(work),
                "CODEX_HOME": str(work),
                "PATH": f"{Path(sys.executable).parent}:{os.defpath}",
                "TENNIS_MATCH_CHECK_DIR": str(check_directory),
            },
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    assert result.returncode == 0, result.stderr
    assert set(result.stdout.splitlines()) == {
        "IP connection denied",
        "annotation.json is valid",
    }
    assert (work / "annotation.json").read_bytes() == b"synthetic candidate"


def test_annotation_sandbox_preflight_fails_without_a_verified_probe(
    tmp_path: Path,
) -> None:
    binary = shutil.which("true")
    assert binary is not None
    with pytest.raises(RuntimeError, match="Cannot isolate the network"):
        ai_annotation._require_command_sandbox(binary, tmp_path)


@pytest.mark.parametrize("completed", [True, False], ids=["normal-exit", "deadline"])
def test_annotation_attempt_cleans_up_its_child(
    tmp_path: Path, completed: bool
) -> None:
    worker = """
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from signal import pause

assert sys.stdin.read() == "Annotate"
assert Path(tempfile.gettempdir()) == Path.cwd() / "tmp"
with tempfile.NamedTemporaryFile(prefix="scratch-", delete=False) as scratch:
    scratch.write(b"partial trajectory")
child = subprocess.Popen([sys.executable, "-c", "from signal import pause; pause()"])
Path("child.pid").write_text(str(child.pid))
if sys.argv[1] == "True":
    print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 9}}))
else:
    pause()
"""
    log, stderr = tmp_path / "events.jsonl", tmp_path / "error.log"
    detail: dict = {}
    command_line = [sys.executable, "-c", worker, str(completed)]
    if completed:
        ai_annotation._invoke(
            command_line,
            tmp_path,
            "Annotate",
            log,
            stderr,
            detail,
            5,
            check_directory=tmp_path,
        )
        assert detail["usage"] == {"input_tokens": 9}
    else:
        with pytest.raises(TimeoutError, match="attempt deadline"):
            ai_annotation._invoke(
                command_line,
                tmp_path,
                "Annotate",
                log,
                stderr,
                detail,
                2,
                check_directory=tmp_path,
            )
    (scratch,) = (tmp_path / "tmp").glob("scratch-*")
    assert scratch.read_bytes() == b"partial trajectory"
    try:
        descriptor = open_pidfd(int((tmp_path / "child.pid").read_text()))
    except ProcessLookupError:
        return
    try:
        assert select.select([descriptor], [], [], 2)[0] == [descriptor]
    finally:
        os.close(descriptor)


@pytest.mark.parametrize(
    ("events", "exit_code", "failure"),
    [
        pytest.param(["error", "error", "turn.completed"], 0, None, id="reconnected"),
        pytest.param(["error", "error"], 0, "completed turns 0", id="gave-up"),
        pytest.param(["error", "turn.failed"], 1, "failed turn True", id="failed-turn"),
        pytest.param(["turn.failed", "turn.completed"], 0, "failed turn True", id="one-turn-failed"),
    ],
)
def test_annotation_attempt_survives_a_reconnection(
    tmp_path: Path, events: list[str], exit_code: int, failure: str | None
) -> None:
    worker = f"""
import json, sys
sys.stdin.read()
for number, kind in enumerate({events!r}, 1):
    print(json.dumps({{"type": kind, "message": f"Reconnecting... {{number}}/5", "usage": {{"input_tokens": 9}}}}))
sys.exit({exit_code})
"""
    detail: dict = {}

    def attempt() -> None:
        ai_annotation._invoke(
            [sys.executable, "-c", worker],
            tmp_path,
            "Annotate",
            tmp_path / "events.jsonl",
            tmp_path / "error.log",
            detail,
            5,
            check_directory=tmp_path,
        )

    if failure is None:
        attempt()
        assert detail["usage"] == {"input_tokens": 9}
    else:
        with pytest.raises(RuntimeError, match=failure) as error:
            attempt()
        # The reason says what Codex met, not only that it stopped.
        if events.count("error"):
            assert f"Reconnecting... {events.count('error')}/5" in str(error.value)
    messages = [f"Reconnecting... {number}/5" for number in range(1, events.count("error") + 1)]
    assert detail.get("stream_errors", []) == messages
