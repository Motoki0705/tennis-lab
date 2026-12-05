"""Video-batch adoption through typed clip artifacts and published scene pointers."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tasks.person_tracking.sequence import TrackEvidence
from src.tennis_scene.archive import load_scene_result
from src.tennis_scene.ball_event_labels import EventSource
from src.tennis_scene.ball_event_schema import ball_event_metadata
from src.tennis_scene.pipeline.components.events.event_detection import (
    EventDetectionInput,
)
from src.tennis_scene.pipeline.components.people.kpr_identity_features import (
    KPR_CHECKPOINT,
)
from src.tennis_scene.pipeline.components.people.person_tracking import (
    PersonTrackingInput,
    PersonTrackingOutput,
)
from src.tennis_scene.pipeline.components.people.player_identity_features import (
    IDENTITY_FEATURES_NODE,
    CachedClipIdentityFeatures,
    IdentityFeaturesInput,
)
from src.tennis_scene.pipeline.components.people.player_selection import (
    PlayerSelectionInput,
    PlayerSelectionOutput,
)
from src.tennis_scene.pipeline.contracts import ComponentIO, InputPort
from src.tennis_scene.pipeline.orchestration import identity_publication
from src.tennis_scene.pipeline.orchestration.clip_inputs import (
    resolve_dataset_clip,
    select_dataset_clips,
)
from src.tennis_scene.pipeline.orchestration.dataset_publication import (
    completed_annotation,
)
from src.tennis_scene.pipeline.recipes.assets import enabled_model_assets
from src.tennis_scene.pipeline.runtime.errors import ReconstructionUnavailable
from src.tennis_scene.pipeline.storage.scene_index import annotation_scene_path
from src.tennis_scene.pipeline.storage.scene_pointers import ScenePointerUpdateError
from src.tennis_scene.player_identity.linking_config import PlayerIdentityLinkingConfig
from src.tennis_scene.player_identity.sidecars import (
    identity_feature_reference,
    load_player_identity_sidecars,
    pipeline_identity_inputs_digest,
)
from src.tennis_scene.player_identity_schema import (
    PLAYER_IDENTITY_FIELDS,
    validate_scene_player_identities,
)
from src.tennis_scene.schema import SceneResult, validate_scene_result_arrays
from tests.integration.tennis_scene.test_event_detection_cache import _event_config
from tests.integration.tennis_scene.test_video_batch import execute, harness
from tests.support.tennis_scene.annotations import with_fixture_ball_events
from tests.unit.tennis_scene.pipeline.test_auto_pipeline import (
    _camera,
    camera_stages,
    inputs,
    materialize_assets,
)


class DetailedEventFixture:
    io = ComponentIO("event_detection", EventDetectionInput, SceneResult, {"scene": InputPort("scene_result", 2)},
                     "scene_result", 4)

    def cache_identity(self) -> dict[str, str]:
        return {"fixture": "detailed_annotation"}

    def process(self, inputs: EventDetectionInput) -> SceneResult:
        scene: SceneResult = with_fixture_ball_events(inputs.scene)
        provenance = scene.metadata["ball_events"]["provenance"]
        return replace(
            scene, metadata={**scene.metadata, "scene_schema_version": 4,
                             "ball_events": ball_event_metadata("annotation", provenance, scene_version=4)},
            ball_event_in_point=None, ball_event_subtype=np.array([11], np.uint8),
        )


@pytest.fixture
def linked_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pipeline, dataset, clips, stages, _ = harness(tmp_path, monkeypatch)
    court, one_player, balls = inputs()
    cameras = [_camera("cam0", [-8., -16., 9.]), _camera("cam1", [8., -16., 9.]), _camera("cam2", [5., 16., 9.])]
    frames = one_player.num_frames
    t: NDArray[np.float64] = np.arange(frames, dtype=np.float64)
    flight = np.column_stack((1.0 + 0.05 * t, -8.0 + 0.3 * t, 0.07 + 0.11 * np.abs(t - 9.0)))
    balls = tuple(replace(ball, uv_px=camera.project(flight)[0].astype(np.float32))
                  for ball, camera in zip(balls, cameras, strict=True))
    far = np.empty((frames, 17, 3))
    far[..., 0], far[..., 1], far[..., 2] = np.linspace(-.3, .3, 17), 4., np.linspace(.4, 1.85, 17)
    second = np.stack([camera.project(far)[0] for camera in cameras]).astype(np.float32)[:, :, None]
    people = replace(
        one_player, uv_px=np.concatenate((one_player.uv_px, second), axis=2),
        confidence=np.repeat(one_player.confidence, 2, axis=2),
        observed=np.repeat(one_player.observed, 2, axis=2), local_track_ids=np.tile([0, 1], (3, 1)),
    )
    stages.update(camera_stages(court, people, balls))
    stages["event_detection"] = DetailedEventFixture()

    for v, camera in enumerate(cameras):
        name = camera.camera_id
        det = stages[f"person_detection/{name}"]
        points = people.uv_px[v].reshape(-1, 17, 2)
        boxes = np.concatenate((points.min(axis=1) - 4, points.max(axis=1) + 4), axis=1)
        det.result = replace(det.result, boxes_xyxy=boxes)
        pose = stages[f"person_pose_features/{name}"]
        pose.result = replace(pose.result, keypoints=np.concatenate(
            (people.uv_px[v], people.confidence[v, ..., None]), axis=-1).reshape(-1, 17, 3))
        app = stages[f"person_appearance_features/{name}"]
        vectors = np.zeros((frames, 2, 1280), np.float32)
        vectors[:, 0, 0] = vectors[:, 1, 1] = 1
        app.result = replace(app.result, embeddings=vectors.reshape(-1, 1280), appearance_valid=np.ones(frames * 2, bool))

        def appearance(request, stage=app):
            # Same court-local rows after the change of ends, opposite people.
            stored = stage.result
            if request.video.path.parent.name == "clip_001":
                stored = replace(stored, embeddings=stored.embeddings.reshape(frames, 2, 1280)[:, ::-1].reshape(-1, 1280))
            return stored

        def tracking(request: PersonTrackingInput) -> PersonTrackingOutput:
            det, pose, app = request.detections, request.poses, request.appearance
            assert det.source_rows is not None
            evidence = TrackEvidence(
                det.source_rows.reshape(frames, 2).T, pose.keypoints.reshape(frames, 2, 17, 3).transpose(1, 0, 2, 3),
                app.embeddings.reshape(frames, 2, 1280).transpose(1, 0, 2), app.appearance_valid.reshape(frames, 2).T,
                app.encoder, app.encoder_identity,
            )
            return PersonTrackingOutput(request.video.camera_id, np.array([0, 1], np.int64),
                det.boxes_xyxy.reshape(frames, 2, 4).transpose(1, 0, 2), np.ones((2, frames), bool), ((0,), (1,)), (), evidence)

        def selection(request: PlayerSelectionInput) -> PlayerSelectionOutput:
            tracks = request.tracks
            return PlayerSelectionOutput(request.video.camera_id, tracks.track_ids, tracks.observed, tracks,
                np.broadcast_to(np.arange(2, dtype=np.int64)[:, None], (2, frames)), {})

        monkeypatch.setattr(app, "process", appearance)
        monkeypatch.setattr(stages[f"person_tracking/{name}"], "process", tracking)
        monkeypatch.setattr(stages[f"player_selection/{name}"], "process", selection)

    return pipeline, dataset, clips, stages


@pytest.fixture
def linked_batch_with_publication_identity(linked_batch, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pipeline, _, _, stages = linked_batch
    del stages["event_detection"]
    materialize_assets(enabled_model_assets(pipeline.config).values(), tmp_path, court=pipeline.config.court_kp)
    monkeypatch.delattr(pipeline, "publication_identity")
    return linked_batch


def _published(clip: Path) -> Path:
    root = clip / "annotations" / "tennis_scene"
    archive: Path = annotation_scene_path(root, json.loads((root / "annotation.json").read_text()))
    return archive


def _marker(clip: Path) -> dict[str, Any]:
    marker: dict[str, Any] = json.loads((clip / "annotations/tennis_scene/annotation.json").read_text())
    return marker


@pytest.mark.parametrize("event_source", ["annotation", "rule", "refiner"])
def test_batch_links_swapped_players_and_publishes_exact_v5(
    linked_batch, event_source: EventSource, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline, dataset, clips, stages = linked_batch
    if event_source != "annotation":
        del stages["event_detection"]
    if event_source == "refiner":
        checkpoint = pipeline.config.roots.checkpoint_root / "refiner.ckpt"
        checkpoint.parent.mkdir(exist_ok=True)
        checkpoint.write_bytes(b"asset")
        bound = resolve_dataset_clip(dataset, select_dataset_clips(dataset)[0])
        pipeline.config = replace(pipeline.config, event_detection=_event_config("refiner", pipeline.config, bound, tmp_path, monkeypatch))
    baseline = execute(pipeline, dataset)
    assert baseline.exit_code == 0, baseline.outcomes
    originals = [_published(clip) for clip in clips]
    pipeline.config = replace(pipeline.config, player_identity_linking=PlayerIdentityLinkingConfig())
    linked = execute(pipeline, dataset)
    assert linked.exit_code == 0, linked.outcomes
    progress = json.loads(linked.progress_path.read_text())
    record = progress["player_identity_linking"]
    assert record["status"] == "complete"
    assert record["anchor_clip_id"] == "video_000/clip_000"
    assert set(record["clips"]) == {"video_000/clip_000", "video_000/clip_001"}
    assert all(outcome.status == "generated" for outcome in linked.outcomes)
    for outcomes in progress["nodes"].values():
        assert outcomes[IDENTITY_FEATURES_NODE]["status"] == "executed"
        assert not any(name.startswith("person_appearance_features") and entry["status"] != "cached"
                       for name, entry in outcomes.items())
    registry, links = record["identity_registry"], record["player_identity_links"]
    sidecars = load_player_identity_sidecars(
        Path(registry["path"]), Path(links["path"]), registry_sha256=registry["sha256"], links_sha256=links["sha256"],
    )
    bindings = {}
    for clip in clips:
        directory = clip / "annotations/tennis_scene"
        index = json.loads((directory / "scene.json").read_bytes())
        bindings[index["source"]["clip_id"]] = (
            _marker(clip)["clip_manifest_sha256"],
            identity_feature_reference(directory, index),
        )
    assert sidecars.links["base_manifest_sha256"] == pipeline_identity_inputs_digest(
        (clip_id, *bindings[clip_id]) for clip_id in sidecars.per_clip
    )
    for i, (before, clip) in enumerate(zip(originals, clips, strict=True)):
        published = _published(clip)
        assert linked.plan.exports[f"video_000/clip_{i:03d}"] == published
        scene = load_scene_result(published)
        assert scene.metadata["player_identities"]["source"] == "auto_link"
        base_scene = load_scene_result(before)
        assert scene.metadata["ball_events"] == base_scene.metadata["ball_events"]
        if event_source == "annotation":
            assert base_scene.schema_version == 4 and scene.metadata["ball_events"]["version"] == 2
        else:
            assert base_scene.schema_version == 3 and scene.metadata["ball_events"]["version"] == 1
            assert scene.ball_event_score is not None and scene.ball_event_score.size > 0
            if event_source == "refiner":
                np.testing.assert_allclose(scene.ball_event_score, [0.8])
                np.testing.assert_array_equal(scene.ball_event_frame, [4])
            else:
                assert scene.ball_event_kind is not None and 1 in scene.ball_event_kind
        assert scene.metadata["ball_events"]["source"] == event_source
        validate_scene_result_arrays(scene)
        validate_scene_player_identities(scene, version=5)
        sidecars.validate_scene(f"video_000/clip_{i:03d}", scene)
        np.testing.assert_array_equal(scene.player_global_id_index, [i, 1 - i])
        with ZipFile(before) as base, ZipFile(published) as adopted:
            assert set(adopted.namelist()) - set(base.namelist()) == {f"{name}.npy" for name in PLAYER_IDENTITY_FIELDS}
            assert all(adopted.read(name) == base.read(name) for name in base.namelist())
    if event_source == "annotation":
        assert [outcome.status for outcome in execute(pipeline, dataset).outcomes] == ["skipped", "skipped"]


def test_failed_clip_blocks_video_publication(linked_batch, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline, dataset, clips, stages = linked_batch
    pipeline.config = replace(pipeline.config, player_identity_linking=PlayerIdentityLinkingConfig())
    stage = stages["person_appearance_features/cam0"]
    original = stage.process

    def fail_second(request):
        if request.video.path.parent.name == "clip_001":
            raise ReconstructionUnavailable("fixture_missing_features", "synthetic failed clip")
        return original(request)

    monkeypatch.setattr(stage, "process", fail_second)
    result = execute(pipeline, dataset)
    assert [outcome.status for outcome in result.outcomes] == ["blocked", "failed"]
    progress = json.loads(result.progress_path.read_text())
    assert progress["player_identity_linking"]["status"] == "blocked"
    assert not list(dataset.rglob("player_identity_links.json"))
    assert not any((clip / "annotations" / "tennis_scene" / "annotation.json").exists() for clip in clips)


def test_legacy_v3_event_annotation_is_rejected_before_execution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline, dataset, _, stages, events = harness(tmp_path, monkeypatch, count=1)
    bound = resolve_dataset_clip(dataset, select_dataset_clips(dataset)[0])
    config = _event_config("annotation", pipeline.config, bound, tmp_path, monkeypatch)
    pipeline.config = replace(pipeline.config, event_detection=config, player_identity_linking=PlayerIdentityLinkingConfig())
    with pytest.raises(ValueError, match="requires v3 rule/refiner events or v4 detailed annotation events"):
        execute(pipeline, dataset, continue_on_error=False)
    assert not events
    assert stages["court_detection/cam0"].calls == 0


@pytest.mark.parametrize("enabled", [True, False], ids=["settings", "disabled"])
def test_linking_settings_and_disable_switch_publication_with_cached_upstream(
    linked_batch_with_publication_identity, enabled: bool,
) -> None:
    pipeline, dataset, clips, _ = linked_batch_with_publication_identity
    options = PlayerIdentityLinkingConfig()
    pipeline.config = replace(pipeline.config, player_identity_linking=options)
    first = execute(pipeline, dataset)
    assert first.exit_code == 0
    first_identity = [_marker(clip)["publication_identity_sha256"] for clip in clips]

    new_options = replace(options, margin_mode="row_margin") if enabled else None
    pipeline.config = replace(pipeline.config, player_identity_linking=new_options)
    if not enabled:
        with pytest.raises(ValueError, match="requires every registered clip"):
            execute(pipeline, dataset, clip_ids=["video_000/clip_000"])
        assert [_marker(clip)["publication_identity_sha256"] for clip in clips] == first_identity

        marker_path = clips[0] / "annotations/tennis_scene/annotation.json"
        current_bytes = marker_path.read_bytes()
        marker = json.loads(current_bytes)
        marker["publication_identity_sha256"] = marker.pop("base_publication_identity_sha256")
        marker_path.write_text(json.dumps(marker))
        bound = resolve_dataset_clip(dataset, select_dataset_clips(dataset)[0])
        with pytest.raises(ValueError, match="Stale annotation inputs/model/settings"):
            completed_annotation(bound, pipeline.publication_identity(), replace_linked_video=True)
        marker_path.write_bytes(current_bytes)
    changed = execute(pipeline, dataset)
    assert [outcome.status for outcome in changed.outcomes] == ["generated", "generated"]
    changed_identity = [_marker(clip)["publication_identity_sha256"] for clip in clips]
    assert all(old != new for old, new in zip(first_identity, changed_identity, strict=True))
    for clip in clips:
        scene = load_scene_result(_published(clip))
        if enabled:
            assert scene.metadata["player_identities"]["margin_kind"] == "row_margin"
        else:
            assert scene.schema_version == 3
            assert "player_identity_links_sha256" not in _marker(clip)
    progress = json.loads(changed.progress_path.read_text())
    for nodes in progress["nodes"].values():
        assert nodes["person_appearance_features/cam0"]["status"] == "cached"
    assert [outcome.status for outcome in execute(pipeline, dataset).outcomes] == ["skipped", "skipped"]


def test_kpr_checkpoint_content_is_bound_to_the_publication_identity(linked_batch_with_publication_identity) -> None:
    pipeline, *_ = linked_batch_with_publication_identity
    checkpoint = pipeline.config.roots.checkpoint_root / KPR_CHECKPOINT
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"first test checkpoint")
    pipeline.config = replace(pipeline.config, player_identity_linking=PlayerIdentityLinkingConfig.preset("match_high_occlusion"))
    first = pipeline.publication_identity()
    checkpoint.write_bytes(b"second test checkpoint")
    assert pipeline.publication_identity() != first


class InvalidIdentityRows(CachedClipIdentityFeatures):
    def process(self, inputs: IdentityFeaturesInput):
        if inputs.source.clip_id.endswith("clip_001"):
            camera, *other_cameras = inputs.cameras
            tracks = camera.selection.tracks
            assert tracks.evidence is not None
            rows = tracks.evidence.detection_rows.copy()
            rows[0, 0] = rows[0, 1]
            tracks = replace(tracks, evidence=replace(tracks.evidence, detection_rows=rows))
            camera = replace(camera, selection=replace(camera.selection, tracks=tracks))
            inputs = replace(inputs, cameras=(camera, *other_cameras))
        return super().process(inputs)


def test_row_join_error_preserves_previously_published_video(linked_batch, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline, dataset, clips, _ = linked_batch
    assert execute(pipeline, dataset).exit_code == 0
    original_paths = [_published(clip) for clip in clips]
    original_markers = [_marker(clip) for clip in clips]
    pipeline.config = replace(pipeline.config, player_identity_linking=PlayerIdentityLinkingConfig())
    from src.tennis_scene.pipeline.components.people import player_identity_features

    monkeypatch.setattr(player_identity_features, "CachedClipIdentityFeatures", InvalidIdentityRows)
    with pytest.raises(ValueError, match="source detection row is missing, out of frame or reused"):
        execute(pipeline, dataset, continue_on_error=False)
    assert [_marker(clip) for clip in clips] == original_markers
    assert [_published(clip) for clip in clips] == original_paths


def test_interrupted_video_switch_is_hidden_and_recovers_all_clips(linked_batch, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline, dataset, clips, _ = linked_batch
    assert execute(pipeline, dataset).exit_code == 0
    original_paths = [_published(clip) for clip in clips]
    original_markers = [_marker(clip) for clip in clips]
    pipeline.config = replace(pipeline.config, player_identity_linking=PlayerIdentityLinkingConfig())
    switch = identity_publication.replace_scene_pointers
    written: list[Path] = []

    class WriterStopped(BaseException):
        pass

    def stop_after_one_clip(root: Path, **options):
        if not written:
            switch(root, **options)
            written.append(root)
        # Simulate a stopped writer, including a rollback it cannot finish.
        raise WriterStopped

    with monkeypatch.context() as patch:
        patch.setattr(identity_publication, "replace_scene_pointers", stop_after_one_clip)
        with pytest.raises(WriterStopped):
            execute(pipeline, dataset, continue_on_error=False)
    assert written == [clips[0] / "annotations/tennis_scene"]
    assert _marker(clips[0])["scene_schema_version"] == 5
    assert _marker(clips[1])["scene_schema_version"] == 4
    for clip in clips:
        with pytest.raises(ScenePointerUpdateError, match="pending"):
            _published(clip)

    pipeline.config = replace(pipeline.config, player_identity_linking=None)
    assert [outcome.status for outcome in execute(pipeline, dataset).outcomes] == ["skipped", "skipped"]
    assert [_marker(clip) for clip in clips] == original_markers
    assert [_published(clip) for clip in clips] == original_paths


def test_missing_load_artifact_is_rejected_before_any_model_stage(linked_batch) -> None:
    pipeline, dataset, clips, stages = linked_batch
    assert execute(pipeline, dataset).exit_code == 0
    root = clips[1] / "annotations/tennis_scene"
    index = json.loads((root / "scene.json").read_text())
    descriptor = index["artifacts"]["person_appearance_features/cam0"]["path"]
    (root / descriptor).unlink()
    court = stages["court_detection/cam0"]
    calls = court.calls
    pipeline.config = replace(
        pipeline.config, cache_overwrite=True, player_identity_linking=PlayerIdentityLinkingConfig(),
        component_sources={**pipeline.config.component_sources, "person_appearance_features": "load"},
    )
    with pytest.raises(ValueError, match="Component descriptor path/checksum mismatch"):
        execute(pipeline, dataset, continue_on_error=False)
    assert court.calls == calls
