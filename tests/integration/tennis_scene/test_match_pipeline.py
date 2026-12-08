"""Exercise match build coordination with tiny media and synthetic inference."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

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
from src.tennis_scene.match_pipeline import events as event_stage
from src.tennis_scene.match_pipeline.events import EventEstimate, make_annotation
from src.tennis_scene.match_pipeline.progress import StageResult
from src.tennis_scene.pipeline.components.events.event_detection import (
    EventDetectionConfig,
)
from src.tennis_scene.pipeline.imports.scene_events import replay_scene_events
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_export import export_scene
from src.tennis_scene.schema import SceneResult
from src.utils.io import json_value, write_json_atomic
from src.utils.video import VideoWriter
from tests.unit.tennis_scene.conftest import v2_scene as v2_scene

CLIP = "clip_000"
CAMERAS = ("cam0", "cam1", "cam2")


def _source(layout: MatchLayout) -> None:
    layout.raw_dir.mkdir(parents=True)
    for index, camera in enumerate(CAMERAS):
        with VideoWriter(layout.raw_video(camera), fps=30000 / 1001) as writer:
            for value in (20, 80, 160, 230):
                writer.write_frame(np.full((48, 64, 3), value + index, np.uint8))
    save_annotation(
        layout,
        HumanAnnotationProject(
            match_id=layout.match_id,
            sources=[
                ClipSource(layout.raw_video(camera), camera, 0.0) for camera in CAMERAS
            ],
            clips=[Clip(CLIP, 0.0, 0.1, key=CLIP)],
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
) -> None:
    source = MatchLayout(tmp_path / "match_001")
    output = MatchLayout(tmp_path / "output" / "match_001")
    _source(source)
    original = {
        p.relative_to(source.root): p.read_bytes()
        for p in source.root.rglob("*")
        if p.is_file()
    }
    calls: list[str] = []
    state = {"interrupt": True}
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

    # These steps normally need the learned models and camera calibration.
    for stage in (
        "seed_courts",
        "build_court",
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
        path = layout.ball_positions_json(CLIP)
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
        return event_stage.annotate_events(layout, clip, workspace, **options)

    def link(_layout, clips, _runtime, _code) -> StageResult:
        calls.append("link_identities")
        (clip,) = clips
        assert output.ball_events_json(CLIP).exists()
        return _install_scene(clip, v2_scene)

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

    assert command.main(args) == 1
    ledger = output.root.parent / ".match_001-build" / "progress.json"
    assert (
        json.loads(ledger.read_text())["stages"]["ball_events/clip_000"]["reason"]
        == "fixture interruption"
    )
    assert not output.manifest_json.exists()
    state["interrupt"] = False
    assert command.main(args) == 0
    assert verify_match_manifest(output.root)["clips"] == 1
    (adopted,) = read_annotated_match(output.root, verify_exports=True).clips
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
        "candidates_and_tracks",
        "build_upstream_scenes",
        "annotate_ball",
        "triangulate",
        "annotate_events",
        "annotate_events",
        "build_tracked_scenes",
        "adopt_tracked_scenes",
        "publish_events",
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
    assert calls.count("annotate_ball") == 1
