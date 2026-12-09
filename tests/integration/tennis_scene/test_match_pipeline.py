"""Exercise match build coordination with tiny media and synthetic inference."""

from __future__ import annotations

import hashlib
import json
import os
import select
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest

from src.tasks.base.annotation.workers.processes import open_pidfd
from src.tasks.court_detection.geometry.video_shared.candidates import (
    read_frozen_candidates,
)
from src.tasks.court_detection.inference import regions
from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match
from src.tennis_scene.analytics.match_build.build import PolicyChoice
from src.tennis_scene.ball_events.annotation import read_event_annotation
from src.tennis_scene.ball_positions import MatchBallPositions
from src.tennis_scene.human_annotation.point_outcome_review import build_review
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
from src.tennis_scene.match_manifest import read_match_inventory, verify_match_manifest
from src.tennis_scene.match_pipeline import __main__ as command
from src.tennis_scene.match_pipeline import ai_annotation, publication
from src.tennis_scene.match_pipeline import geometry as geometry_stage
from src.tennis_scene.match_pipeline import inputs as input_stage
from src.tennis_scene.match_pipeline.deadline import supervise
from src.tennis_scene.match_pipeline.progress import MatchProgress, StageResult
from src.tennis_scene.pipeline.components.events.event_detection import (
    EventDetectionConfig,
)
from src.tennis_scene.pipeline.imports.scene_events import replay_scene_events
from src.tennis_scene.pipeline.orchestration.identity_publication import (
    publish_tracked_video,
)
from src.tennis_scene.pipeline.runtime.inference_runtime import ModelSpec
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_export import export_scene
from src.tennis_scene.player_identity.descriptors import ClipAppearance
from src.tennis_scene.player_identity.linking import ClipDescriptors, link_players
from src.tennis_scene.player_identity.linking_config import (
    CLIP_CACHED,
    PlayerIdentityLinkingConfig,
)
from src.tennis_scene.point_outcomes import (
    read_match_point_outcomes,
    review_input_sha256,
)
from src.tennis_scene.schema import SceneResult
from src.utils.checksum import dual_sha256
from src.utils.configuration import PathRole
from src.utils.io import json_value, write_json_atomic
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import ScoreCount
from src.utils.video import VideoWriter, read_video_frame
from tests.support.tennis_scene.video_dataset import write_clip_metadata
from tests.unit.tasks.court_detection.inference.test_unified_predictor import (
    geometry_prediction,
)
from tests.unit.tennis_scene.conftest import v2_scene as v2_scene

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


def _install_scene(clip, base: SceneResult) -> StageResult:
    root, source = clip.inputs.scene_dir, clip.media.source
    base = replace(
        base,
        width=64,
        height=48,
        fps=source.fps,
        court_kp=np.repeat(base.court_kp[:1], 3, axis=0),
        court_vis=np.repeat(base.court_vis[:1], 3, axis=0),
        ball_uv=np.repeat(base.ball_uv[:1], 3, axis=0),
        ball_vis=np.repeat(base.ball_vis[:1], 3, axis=0),
        human_kp_2d=np.repeat(base.human_kp_2d[:, :1], 3, axis=1),
        human_kp_vis=np.repeat(base.human_kp_vis[:, :1], 3, axis=1),
        metadata={
            **base.metadata,
            "pipeline_contract": "declared_components_v1",
            "status": "success",
            "validity_statistics": {},
            "court_reference": {
                "camera_ids": list(CAMERAS),
                "camera_fits": [
                    {"K": np.eye(3).tolist(), "R": np.eye(3).tolist(), "t": [0, -y, -2]}
                    for y in (-3, 5, 8)
                ],
            },
            "camera_ids": list(CAMERAS),
            "dataset_clip_id": source.clip_id,
        },
    )
    store = ClipStore(root, json_value(source))
    ref = store.publish(
        "scene_assembly",
        base,
        ArtifactCodec(SceneResult),
        schema="scene_result",
        version=2,
        identity={"fixture": "scene"},
        dependencies={},
        provenance={},
    )
    export_scene(store, base, ref, node="scene_assembly")
    _, path, _ = replay_scene_events(
        root,
        EventDetectionConfig(
            "annotation", match_directory=clip.inputs.clip_dir.parent.parent
        ),
        code_commit="a" * 40,
        code_identity="b" * 64,
    )
    config = root / "configs" / "fixture.yaml"
    config.parent.mkdir(exist_ok=True)
    config.write_text("device: cpu\n")
    marker = root / "annotation.json"
    write_json_atomic(
        marker,
        {
            "clip_id": source.clip_id,
            "scene_index": "scene.json",
            "scene_result": path.relative_to(root).as_posix(),
            "pipeline_config": config.relative_to(root).as_posix(),
            "clip_manifest_sha256": clip.inputs.manifest_sha256,
            "media_sha256": clip.inputs.media_sha256,
        },
    )
    return StageResult((marker, path, config, store.index_path))


def _estimate() -> dict:
    return {
        "reference_camera": "cam1",
        "ball": {
            camera: [
                {"frame": 0, "state": "observed", "xy": [22, 24]},
                {"frame": 1, "state": "estimated", "xy": [23, 25]},
                {"frame": 2, "state": "out_of_frame", "xy": None},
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


def test_match_command_resumes_from_raw_edits_and_creates_inventory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    v2_scene: SceneResult,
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
    monkeypatch.setenv("TENNIS_RUN_ID", "fixture")
    monkeypatch.setenv("TENNIS_GPU_RESOURCE", "all")
    monkeypatch.setenv("TENNIS_LAB_DINO_EXTENSION", shutil.which("true") or "/bin/true")
    monkeypatch.setattr(command, "checkout_identity", lambda _: ("a" * 40, "b" * 64))
    monkeypatch.setattr(
        command,
        "TennisSceneOrchestrator",
        lambda _: SimpleNamespace(
            code_identity="c" * 64,
            publication_identity=lambda: {"assets": "fixture"},
        ),
    )
    monkeypatch.setattr(command, "bind_court", lambda match, cfg, _: (None, cfg))
    monkeypatch.setattr(
        command,
        "read_court_side",
        lambda *_: SimpleNamespace(decision=SimpleNamespace(camera_ids=CAMERAS)),
    )
    monkeypatch.setattr(
        ai_annotation,
        "StoreReader",
        lambda _: SimpleNamespace(
            descriptor=lambda _: {
                "payload": {
                    "geometry": {
                        "document": {
                            "camera_fits": [
                                {"camera_center_court_m": [0, y, 2]} for y in (-3, 5, 8)
                            ],
                        }
                    }
                }
            },
        ),
    )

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
        lambda: SimpleNamespace(predict=predict),
    )
    monkeypatch.setattr(
        geometry_stage.CourtKPModule, "model_specs", lambda _: {"court": court_model}
    )
    monkeypatch.setattr(geometry_stage.CourtKPModule, "asset_identities", lambda _: {})

    def seed(*args) -> StageResult:
        calls.append("seed_courts")
        result: StageResult = geometry_stage.seed_courts(*args)
        return result

    monkeypatch.setattr(command, "seed_courts", seed)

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

    # These steps normally need the learned models and camera calibration.
    for stage in (
        "observe",
        "build_court_side",
        "candidates_and_tracks",
        "build_upstream_scenes",
        "triangulate",
        "build_tracked_scenes",
        "adopt_tracked_scenes",
        "publish_events",
    ):

        def synthetic(*args, name=stage, **kwargs) -> StageResult:
            calls.append(name)
            return StageResult(())

        monkeypatch.setattr(command, stage, synthetic)

    simultaneous = Barrier(3, timeout=4)
    attempts: dict[str, int] = dict.fromkeys(CLIPS, 0)

    def codex(argv, work, prompt, log, stderr, detail, limit):
        name = work.name
        attempts[name] += 1
        scratch = work / "tmp" / "trajectory.json"
        if attempts[name] == 1:
            simultaneous.wait()
            assert {p.name for p in work.iterdir()} == {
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
        assert argv[1] == "exec"
        assert Path(argv[argv.index("-C") + 1]) == Path(".")
        assert "--ignore-user-config" in argv
        assert "project_doc_max_bytes=0" in argv
        assert "sandbox_workspace_write.exclude_slash_tmp=true" in argv
        assert "sandbox_workspace_write.exclude_tmpdir_env_var=true" in argv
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

    def link(layout, clips, _runtime, _code) -> StageResult:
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
            np.array([0], np.int32),
            CAMERAS,
            CLIP_CACHED,
            "b" * 64,
            np.broadcast_to(np.array([1.0, 0.0]), (1, 3, 1, 2)).copy(),
            np.ones((1, 3, 1), bool),
            np.array([1.0]),
        )
        tracking = {}
        descriptors = []
        for index, clip in enumerate(clips):
            _install_scene(clip, v2_scene)
            key = clip.media.source.clip_id
            store = ClipStore(clip.inputs.scene_dir, json_value(clip.media.source))
            # The publisher pins this component by digest and reads the typed event result.
            tracking[key] = store.publish(
                "multiview_tracking",
                v2_scene,
                ArtifactCodec(SceneResult),
                schema="fixture_tracking",
                version=1,
                identity={"fixture": "tracking"},
                dependencies={},
                provenance={},
            ).sha256
            descriptors.append(ClipDescriptors(key, float(index), appearance))
        result = link_players(descriptors, config, identity_scope=layout.match_id)
        return StageResult(
            publish_tracked_video(
                layout.player_identity_store,
                clips,
                result,
                config,
                tracking=tracking,
                evidence=dict.fromkeys(tracking, {"fixture": "appearance"}),
                code="a" * 64,
                pipeline_yaml="device: cpu\n",
            )
        )

    monkeypatch.setattr(command, "link_identities", link)
    args = [
        str(source.root),
        "--output",
        str(output.root),
        "--players-per-side",
        "1",
        "--codex-binary",
        "true",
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
    assert "triangulate" not in calls
    assert not output.manifest_json.exists()
    camera = CAMERAS[0]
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
    state["interrupt"] = False
    assert command.main(args) == 1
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
    assert not (output.clip_scene_dir(CLIP) / "exports/old.npz").exists()
    assert not list(output.root.rglob("*.lock"))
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
        "observe",
        "build_court_side",
        *(["candidates_and_tracks"] * len(CLIPS)),
        "build_upstream_scenes",
        *(["triangulate"] * len(CLIPS)),
        "build_tracked_scenes",
        "adopt_tracked_scenes",
        "publish_events",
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
    assert (
        read_event_annotation(
            output.ball_events_json(CLIPS[1])
        ).point_outcome.winner_team
        is None
    )
    ball = MatchBallPositions.model_validate_json(
        output.ball_positions_json(CLIP).read_bytes()
    )
    assert ball.cameras["cam2"].frames[0].xy == (22.0, 24.0)
    assert ball.cameras["cam2"].frames[0].pts is None
    completed = json.loads(ledger.read_text())["stages"][f"ai_annotation/{CLIP}"][
        "details"
    ]
    assert completed["usage"]["input_tokens"] == 27
    assert completed["attempts"] == 3
    assert not (workspace / "ai_annotation" / CLIP).exists()
    assert not source.clips_dir.exists()
    assert {
        p.relative_to(source.root): p.read_bytes()
        for p in source.root.rglob("*")
        if p.is_file()
    } == original
    assert command.main([*args, "--export-crf", "18"]) == 1

    statistics = tmp_path / "statistics"
    analytics_args = [
        *args,
        "--statistics-output",
        str(statistics),
        "--statistics-database",
        "cleanup",
        "--strict",
    ]
    analytics_calls = []

    def downstream(match, path, *, mode, choice, database_lifetime):
        assert (match, path, mode, choice, database_lifetime) == (
            output.root,
            statistics,
            "reviewed_sequence",
            PolicyChoice("strict"),
            "cleanup",
        )
        inventory = read_match_inventory(match)
        inventory.verify_file(output.point_outcome_review_json)
        review = read_match_point_outcomes(output)
        analytics_calls.append(inventory.reconstruction_checksums_sha256)
        return {"status": "complete" if review.review.rounds else "waiting_for_input"}

    monkeypatch.setattr(command, "build_match_analytics", downstream)
    original_inventory = read_match_inventory(output.root)
    assert command.main(analytics_args) == 3
    assert (
        json.loads(capsys.readouterr().out.splitlines()[-1])["analytics"]["status"]
        == "waiting_for_input"
    )

    outcome = read_match_point_outcomes(output)
    clip_id = output.clip_id(CLIP)
    write_json_atomic(
        output.point_outcome_review_json,
        {
            "schema_version": 1,
            "match_id": output.match_id,
            "created_by": "human",
            "rounds": [
                {
                    "date": "2026-12-09",
                    "reviewer": {"kind": "human", "role": "human"},
                    "points": [
                        {
                            "clip_name": CLIP,
                            "input_sha256": review_input_sha256(
                                outcome.drafts[clip_id],
                                outcome.annotation_digests()[clip_id],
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
    assert command.main(analytics_args) == 0
    resumed = capsys.readouterr().out.splitlines()
    assert "manifest: reused" in resumed
    assert json.loads(resumed[-1])["analytics"]["status"] == "complete"
    current = read_match_inventory(output.root)
    assert current.manifest_sha256 == original_inventory.manifest_sha256
    assert current.checksums_sha256 != original_inventory.checksums_sha256
    assert analytics_calls == [original_inventory.reconstruction_checksums_sha256] * 2

    output.clip_video(CLIP, "cam2").write_bytes(b"changed")
    assert command.main(analytics_args) == 1
    assert len(analytics_calls) == 2
    assert attempts == {CLIP: 3, CLIPS[1]: 2, CLIPS[2]: 1}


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
    assert {path: path.read_bytes() for path in output.annotation_files} == saved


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
                "terminal_event_id": None,
                "deciding_contact_event_id": None,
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

    page = build_review(layout, tmp_path / "review")
    assert page.is_file()
    video = page.parent / f"{CLIP}.mp4"
    frame = read_video_frame(video, 1)
    assert frame.original_size == (1440, 540)
    positions = [(135, 240), (135, 720), (135, 1200), (405, 240), (405, 720)]
    np.testing.assert_allclose(
        [float(frame.frame[y, x, 0]) for y, x in positions],
        [45, 75, 105, 135, 165],
        atol=3,
    )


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
            command_line, tmp_path, "Annotate", log, stderr, detail, 5
        )
        assert detail["usage"] == {"input_tokens": 9}
    else:
        with pytest.raises(TimeoutError, match="attempt deadline"):
            ai_annotation._invoke(
                command_line, tmp_path, "Annotate", log, stderr, detail, 2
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
