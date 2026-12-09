"""Exercise match build coordination with tiny media and synthetic inference."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.tasks.court_detection.geometry.video_shared.candidates import (
    read_frozen_candidates,
)
from src.tasks.court_detection.inference import regions
from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match
from src.tennis_scene.ball_events.annotation import read_event_annotation
from src.tennis_scene.human_annotation.project import (
    Clip,
    ClipSource,
    HumanAnnotationProject,
)
from src.tennis_scene.human_annotation.storage import save_annotation
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_manifest import verify_match_manifest
from src.tennis_scene.match_pipeline import __main__ as command
from src.tennis_scene.match_pipeline import ball as ball_stage
from src.tennis_scene.match_pipeline import events as event_stage
from src.tennis_scene.match_pipeline import geometry as geometry_stage
from src.tennis_scene.match_pipeline import publication
from src.tennis_scene.match_pipeline.deadline import supervise
from src.tennis_scene.match_pipeline.events import EventEstimate, make_annotation
from src.tennis_scene.match_pipeline.progress import StageResult
from src.tennis_scene.pipeline.components.events.event_detection import (
    EventDetectionConfig,
)
from src.tennis_scene.pipeline.imports.scene_events import replay_scene_events
from src.tennis_scene.pipeline.runtime.inference_runtime import ModelSpec
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_export import export_scene
from src.tennis_scene.schema import SceneResult
from src.utils.checksum import dual_sha256
from src.utils.configuration import PathRole
from src.utils.io import json_value, write_json_atomic
from src.utils.video import VideoWriter, read_video_frame
from tests.unit.tasks.court_detection.inference.test_unified_predictor import (
    geometry_prediction,
)
from tests.unit.tennis_scene.conftest import v2_scene as v2_scene

CLIPS = ("clip_000", "clip_001", "clip_002")
CLIP = CLIPS[0]
CAMERAS = ("cam0", "cam1", "cam2")


def _source(layout: MatchLayout) -> None:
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
            sources=[
                ClipSource(layout.raw_video(camera), camera, 0.0) for camera in CAMERAS
            ],
            clips=[
                Clip(name, section * 0.14, section * 0.14 + 0.1, key=name)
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
            "court_reference": {"camera_ids": list(CAMERAS)},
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


def _event_estimate() -> dict:
    return {
        "player_hint_camera": None,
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
                "player_hint": None,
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
            "deciding_contact_side": -1,
            "terminal_event_id": "net",
            "terminal_frame": 2,
            "winner_side": 1,
            "winner_team": "B",
            "confidence": "high",
            "rationale": "The ball hit the tape.",
            "evidence": {"cameras": ["cam2"], "frames": [2]},
            "winner_consistency": "consistent",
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
) -> None:
    source = MatchLayout(tmp_path / "match_001")
    output = MatchLayout(tmp_path / "output" / "match_001")
    workspace = output.root.parent / ".match_001-build"
    working = MatchLayout(workspace / "working" / output.match_id)
    _source(source)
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
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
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
        command,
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
        return geometry_stage.seed_courts(*args)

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
        return geometry_stage.build_court(*args)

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

    def ball(layout, clip_source, **_kwargs) -> StageResult:
        calls.append("annotate_ball")
        inputs = ball_stage.video_inputs(clip_source, layout.match_id)
        assert tuple(item.annotation.source.camera_id for item in inputs) == CAMERAS
        for item, video in zip(inputs, clip_source.videos, strict=True):
            assert item.annotation.source.media_sha256 == dual_sha256(video.path)
            frames = item.annotation.frames
            assert [frame.frame_index for frame in frames] == [0, 1, 2]
            time_base = Fraction(item.annotation.source.time_base)
            assert [frame.pts * time_base for frame in frames] == [
                0,
                Fraction(1001, 30000),
                Fraction(2002, 30000),
            ]
        path = layout.ball_positions_json(layout.clip_name(clip_source.clip_id))
        write_json_atomic(path, {"clip_id": clip_source.clip_id})
        return StageResult((path,), {"model": "fixture"})

    def fake_event_worker(argv, *, stdout, **_kwargs):
        schema = json.loads(Path(argv[argv.index("--output-schema") + 1]).read_text())
        assert len(schema["$defs"]["Event"]["properties"]["subtype"]["enum"]) == 13
        assert Path(argv[argv.index("-i") + 1]).is_file()
        Path(argv[argv.index("-o") + 1]).write_text(json.dumps(_event_estimate()))
        print(json.dumps({"type": "thread.started", "thread_id": "test"}), file=stdout)
        print(
            json.dumps(
                {
                    "type": "turn.completed",
                    "usage": {
                        "input_tokens": 9,
                        "output_tokens": 2,
                        "cached_input_tokens": 0,
                    },
                }
            ),
            file=stdout,
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(
        event_stage, "subprocess", SimpleNamespace(run=fake_event_worker, DEVNULL=-3)
    )

    def events(layout, clip, workspace, **options) -> StageResult:
        calls.append("annotate_events")
        document = _event_estimate()
        document["point_outcome"]["serve_attempts"][0]["source_event_id"] = "net"
        with pytest.raises(ValueError, match="serve events"):
            make_annotation(
                EventEstimate.model_validate(document),
                clip,
                model="fixture",
                winner_team=None,
            )
        assert options["camera_sides"] == {"cam0": -1, "cam1": 1, "cam2": 1}
        if state["interrupt"]:
            raise RuntimeError("fixture interruption")
        result: StageResult = event_stage.annotate_events(
            layout, clip, workspace, **options
        )
        return result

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
        return StageResult(
            tuple(
                file for clip in clips for file in _install_scene(clip, v2_scene).files
            )
        )

    monkeypatch.setattr(command, "annotate_ball", ball)
    monkeypatch.setattr(command, "annotate_events", events)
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
    assert (
        json.loads(ledger.read_text())["stages"]["ball_events/clip_000"]["reason"]
        == "fixture interruption"
    )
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
        *(["annotate_ball"] * len(CLIPS)),
        "triangulate",
        "annotate_events",
        "annotate_events",
        *(["triangulate", "annotate_events"] * (len(CLIPS) - 1)),
        "build_tracked_scenes",
        "adopt_tracked_scenes",
        "publish_events",
        "link_identities",
        "link_identities",
    ]
    estimate = read_event_annotation(output.ball_events_json(CLIP))
    assert estimate.point_outcome.terminal_cause == "net_error"
    assert estimate.coverage().tolist() == [True, False, True]
    assert (
        json.loads(ledger.read_text())["stages"]["ball_events/clip_000"]["details"][
            "usage"
        ]["input_tokens"]
        == 9
    )
    assert not source.clips_dir.exists()
    assert {
        p.relative_to(source.root): p.read_bytes()
        for p in source.root.rglob("*")
        if p.is_file()
    } == original
    assert command.main([*args, "--export-crf", "18"]) == 1
    output.clip_video(CLIP, "cam2").write_bytes(b"changed")
    assert command.main(args) == 1
    assert calls.count("annotate_ball") == len(CLIPS)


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
