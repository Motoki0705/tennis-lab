"""Exercise the sparse event component on a three-frame assembly."""

from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from src.tasks.ball_refiner_3d.model_io.contracts import RefinerPrediction
from src.tennis_scene.ball_events import detect_scene_events
from src.tennis_scene.ball_events.annotation import annotation_path
from src.tennis_scene.pipeline.components.events.event_detection import (
    EventDetectionConfig,
    EventDetectionInput,
    EventDetectionModule,
)
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.tennis_scene.schema import SceneResult
from src.tennis_scene.visualization.review.gallery import RENDERERS

COMMIT = "0" * 40


@pytest.fixture
def assembly(v2_scene: SceneResult, tmp_path: Path) -> EventDetectionInput:
    clip = "match_001/clip_012"
    v2_scene.metadata["dataset_clip_id"] = clip
    source = ClipSource(clip, tuple(
        SourceVideo(camera, tmp_path / f"{camera}.mp4", digit * 64, 3, 30.0, 640, 360)
        for camera, digit in (("cam1", "b"), ("cam0", "a"))
    ))
    return EventDetectionInput(source, v2_scene)


def _event(identifier: str, frame: int, kind: str, subtype: str, **details: Any) -> dict[str, Any]:
    return {
        "kind": kind, "id": identifier, "frame": frame, "subtype": subtype,
        "frame_uncertainty": 2, "status": "probable", "cameras": ["cam1"],
        "evidence": "Change in direction.", **details,
    }


@pytest.fixture
def annotation(tmp_path: Path, assembly: EventDetectionInput) -> tuple[Path, dict[str, Any]]:
    document = {
        "schema_version": 1,
        "clip_id": assembly.source.clip_id, "fps": 30.0, "num_frames": 3,
        "notes": "The contacts were reviewed from two views.",
        "created_by": "Codex gpt-6.2-sol", "player_hint_camera": "cam0",
        "media_sha256": {"cam0": "a" * 64, "cam1": "b" * 64},
        "unlabelable": [{"start": 1, "end": 2, "reason": "occlusion"}],
        "events": [
            _event("second", 2, "shot", "volley_center", player_hint="far"),
            _event("net", 1, "net", "service_let", status="certain", frame_uncertainty=0),
            _event("bounce", 1, "bounce", "bounce"),
            _event("first", 0, "shot", "serve_overhead", player_hint="near"),
            _event("unknown", 2, "unknown", "unknown", status="uncertain"),
        ],
        "excluded_events": [
            {"id": "recovery", "frame": 2, "old_kind": "shot", "reason": "Outside point."},
        ],
        "point_outcome": {"created_by": "Codex gpt-6.2-sol", "terminal_cause": "unknown", "serve_attempts": []},
    }
    path = annotation_path(tmp_path / "match_001", assembly.source.clip_id)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(document))
    return path, document


@pytest.fixture
def annotation_config(tmp_path: Path, annotation: tuple[Path, dict[str, Any]]) -> EventDetectionConfig:
    return EventDetectionConfig("annotation", match_directory=tmp_path / "match_001")


def _camera_center(scene: SceneResult, y: float) -> None:
    scene.metadata["court_reference"] = {
        "reference_camera": "cam1",
        "camera_ids": ["cam1", "cam0"],
        "camera_fits": [
            {"K": np.eye(3).tolist(), "R": np.eye(3).tolist(), "t": [0.0, y, 2.0]},
            {"K": np.eye(3).tolist(), "R": np.eye(3).tolist(), "t": [0.0, -y, 2.0]},
        ],
    }


@pytest.mark.parametrize(("center_y", "sides"), [(-18., [-1, 0, 0, 1, 0]), (18., [1, 0, 0, -1, 0])])
def test_import_preserves_labels_evidence_and_coverage(
    assembly: EventDetectionInput, annotation: tuple[Path, dict[str, Any]],
    annotation_config: EventDetectionConfig, center_y: float, sides: list[int],
) -> None:
    path, document = annotation
    _camera_center(assembly.scene, center_y)
    module = EventDetectionModule(annotation_config, assembly.source.clip_id, code_commit=COMMIT)
    result = module.process(assembly)
    assert result.schema_version == 4 and assembly.scene.schema_version == 2
    assert result.ball_3d is assembly.scene.ball_3d
    np.testing.assert_array_equal(result.ball_event_side, sides)
    np.testing.assert_array_equal(result.ball_event_frame, [0, 1, 1, 2, 2])
    np.testing.assert_array_equal(result.ball_event_kind, [0, 1, 2, 0, 3])
    np.testing.assert_array_equal(result.ball_event_coverage, [True, False, False])
    np.testing.assert_array_equal(result.ball_event_subtype, [0, 11, 8, 6, 12])
    np.testing.assert_array_equal(result.ball_event_status, [1, 1, 0, 1, 2])
    np.testing.assert_array_equal(result.ball_event_frame_uncertainty, [2, 2, 0, 2, 2])
    assert result.ball_event_in_point is None
    assert result.ball_event_score is None
    assert result.event_evidence["events"][0] == document["events"][3]
    assert result.event_evidence["excluded_events"] == document["excluded_events"]
    assert result.event_evidence["unlabelable"] == document["unlabelable"]
    assert "point_outcome" not in result.event_evidence
    assert result.metadata["ball_events"]["provenance"] == {
        "annotation_sha256": sha256(path.read_bytes()).hexdigest(),
        "labeler": document["created_by"], "labeler_original": document["created_by"],
        "code_commit": COMMIT,
    }


@pytest.mark.parametrize(("field", "value"), [("clip_id", "match_002/clip_012"), ("fps", 30.01), ("num_frames", 4)])
def test_annotation_rejects_wrong_clip_or_timeline(
    assembly: EventDetectionInput, annotation: tuple[Path, dict[str, Any]],
    annotation_config: EventDetectionConfig, field: str, value: object,
) -> None:
    path, document = annotation
    path.write_text(json.dumps({**document, field: value}))
    module = EventDetectionModule(annotation_config, assembly.source.clip_id, code_commit=COMMIT)
    with pytest.raises(ValueError, match="clip_id/fps/frames"):
        module.process(assembly)


@pytest.mark.parametrize("video_hashes", [
    {"cam0": "a" * 64, "cam1": "c" * 64},
    {"cam0": "b" * 64, "cam1": "a" * 64},
    {"cam0": "a" * 64},
], ids=["changed", "swapped", "missing-camera"])
def test_annotation_rejects_different_media_without_digests_in_notes(
    assembly: EventDetectionInput, annotation_config: EventDetectionConfig, video_hashes: dict[str, str],
) -> None:
    _camera_center(assembly.scene, -18.0)
    module = EventDetectionModule(annotation_config, assembly.source.clip_id, code_commit=COMMIT)
    videos = tuple(replace(video, sha256=video_hashes[video.camera_id]) for video in assembly.source.videos
                   if video.camera_id in video_hashes)
    source = replace(assembly.source, videos=videos)
    with pytest.raises(ValueError, match="video SHA-256"):
        module.process(EventDetectionInput(source, assembly.scene))


def test_annotation_rejects_a_clip_outside_the_configured_match(
    annotation_config: EventDetectionConfig,
) -> None:
    with pytest.raises(ValueError, match="does not belong"):
        EventDetectionModule(annotation_config, "match_002/clip_012", code_commit=COMMIT)


@pytest.mark.parametrize("name", ["multiview-v2", "video_000", "明治4cam"])
def test_event_notes_reject_legacy_source_names(
    annotation: tuple[Path, dict[str, Any]], annotation_config: EventDetectionConfig, assembly: EventDetectionInput,
    name: str,
) -> None:
    path, document = annotation
    path.write_text(json.dumps({**document, "notes": f"{name}の再構成を参照"}))
    with pytest.raises(ValueError, match="version-independent descriptions"):
        EventDetectionModule(annotation_config, assembly.source.clip_id, code_commit=COMMIT).process(assembly)


@pytest.mark.parametrize(("problem", "message"), [
    ("status", "status"),
    ("subtype", "Incompatible event kind and subtype"),
    ("duplicate_id", "IDs must be unique"),
    ("uncertainty_overflow", "frame_uncertainty"),
    ("interval", "unlabelable interval"),
    ("wrong_view", "outside the clip camera set"),
    ("missing_view", "require a reference camera"),
    ("net_plane", "center lies on the net"),
    ("changed_asset", "asset changed"),
])
def test_annotation_rejects_invalid_labels_or_reference(
    assembly: EventDetectionInput, annotation: tuple[Path, dict[str, Any]],
    annotation_config: EventDetectionConfig, problem: str, message: str,
) -> None:
    path, document = annotation
    _camera_center(assembly.scene, 0.0 if problem == "net_plane" else -18.0)
    if problem == "status":
        document["events"][0]["status"] = "unknown"
    elif problem == "duplicate_id":
        document["events"][0]["id"] = "first"
    elif problem == "subtype":
        document["events"][1]["subtype"] = "bounce"
    elif problem == "uncertainty_overflow":
        document["events"][0]["frame_uncertainty"] = 256
    elif problem == "interval":
        document["unlabelable"][0]["end"] = 3
    elif problem == "wrong_view":
        document["player_hint_camera"] = "cam2"
    elif problem == "missing_view":
        document["player_hint_camera"] = None
    path.write_text(json.dumps(document))
    module = EventDetectionModule(annotation_config, assembly.source.clip_id, code_commit=COMMIT)
    if problem == "changed_asset":
        path.write_text(json.dumps({**document, "created_by": "changed"}))
    with pytest.raises(ValueError, match=message):
        module.process(assembly)


def test_review_gallery_reads_every_event_format(
    assembly: EventDetectionInput, annotation_config: EventDetectionConfig,
) -> None:
    for config in (annotation_config, EventDetectionConfig("rule")):
        output = EventDetectionModule(config, assembly.source.clip_id, code_commit=COMMIT).io
        assert output.version in RENDERERS["event_detection"][output.output_schema][0]


def test_rule_uses_original_motion_and_reports_coverage(assembly: EventDetectionInput) -> None:
    assembly.scene.ball_3d = np.array([[0., 0., .4], [0., 0., .1], [0., 0., .2]], np.float32)
    assembly.scene.ball_3d_valid = np.ones(3, dtype=bool)
    result = EventDetectionModule(EventDetectionConfig("rule"), assembly.source.clip_id, code_commit=COMMIT).process(assembly)
    np.testing.assert_array_equal(result.ball_event_frame, [1])
    np.testing.assert_array_equal(result.ball_event_kind, [1])
    np.testing.assert_array_equal(result.ball_event_coverage, [False, True, False])
    assert result.ball_event_status is None
    assert result.ball_event_score is not None and result.ball_event_score[0] > 0
    assert [(event.frame, event.kind) for event in detect_scene_events(result)] == [(1, "bounce")]


def test_refiner_verifies_pin_and_uses_real_frame_grid(
    assembly: EventDetectionInput, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "refiner.ckpt"
    checkpoint.write_bytes(b"fixture weights")
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    invalid = EventDetectionConfig("refiner", checkpoint=checkpoint, checkpoint_sha256="a" * 64, fps_tolerance=.06)
    with pytest.raises(ValueError, match="checkpoint SHA-256 mismatch"):
        EventDetectionModule(invalid, assembly.source.clip_id, code_commit=COMMIT)

    class Predictor:
        def predict(self, coordinates: torch.Tensor, missing: torch.Tensor, **settings: Any) -> RefinerPrediction:
            assert settings == {"fps": 30.0, "seed": 42, "fps_tolerance": .06}
            assert missing.tolist() == [[False, True, True]]
            return RefinerPrediction(coordinates, torch.tensor([[[.1, .2, .3], [.7, .4, .6], [.2, .8, .1]]]))

    monkeypatch.setattr(
        "src.tasks.ball_refiner_3d.inference.predictor.RefinerPredictor.from_checkpoint",
        lambda path, *, device: Predictor() if path == checkpoint and device == "cpu" else pytest.fail("Incorrect predictor asset"),
    )
    config = EventDetectionConfig("refiner", checkpoint=checkpoint, checkpoint_sha256=digest, fps_tolerance=.06)
    result = EventDetectionModule(config, assembly.source.clip_id, code_commit=COMMIT).process(assembly)
    np.testing.assert_array_equal(result.ball_event_frame, [1, 1, 2])
    np.testing.assert_array_equal(result.ball_event_kind, [2, 0, 1])
    np.testing.assert_allclose(result.ball_event_score, [.6, .7, .8])
    np.testing.assert_array_equal(result.ball_event_coverage, [True, True, True])
    assert result.metadata["ball_events"]["provenance"]["checkpoint_sha256"] == digest
