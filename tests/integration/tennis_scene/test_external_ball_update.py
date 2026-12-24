"""Check fixed geometry, annotation lineage and recovery at the saved-scene boundary."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.tennis_scene.archive import load_scene_result
from src.tennis_scene.camera_clock import ClipClock
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.pipeline.components.ball.ball_reconstruction import (
    BallReconstructionResult,
)
from src.tennis_scene.pipeline.components.court.camera_alignment import (
    CameraAlignmentOutput,
)
from src.tennis_scene.pipeline.imports.external_ball_geometry import (
    SHARED_ALIGNMENT_NODE,
    SHARED_GEOMETRY,
    PinnedBallCourt,
    prepare_ball_geometry,
    read_prepared_geometry,
)
from src.tennis_scene.pipeline.imports.external_ball_publication import (
    ScenePointers,
    restore_publication,
)
from src.tennis_scene.pipeline.imports.external_ball_update import (
    POSITIONS_NODE,
    TRIANGULATION_NODE,
    update_clip,
)
from src.tennis_scene.pipeline.orchestration.clip_inputs import prepare_video_inputs
from src.tennis_scene.pipeline.orchestration.dataset_publication import (
    completed_annotation,
)
from src.tennis_scene.pipeline.storage import scene_pointers
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_index import (
    annotation_scene_path,
    indexed_scene_path,
)
from src.tennis_scene.pipeline.storage.scene_pointers import ScenePointerUpdateError
from src.tennis_scene.visualization.review.gallery import Review
from src.utils.io import json_value, write_json_atomic
from tests.integration.tennis_scene.test_video_court_side import build, prefix_stores
from tests.support.tennis_scene.annotations import read_published_scene


def test_prepared_ball_checks_geometry_and_recovers_interrupted_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline, _, _, court, pins = prefix_stores(
        tmp_path, monkeypatch, "agreement", registered=True
    )
    side = build(pipeline, court, pins, tmp_path)
    pinned = PinnedBallCourt.load(side.directory, side.digest, court.root, None)
    match = MatchLayout(tmp_path / "match_001")
    clip, *_ = prepare_video_inputs(match.root)
    source, root = clip.media.source, clip.inputs.scene_dir
    store = ClipStore(root, json_value(source))
    reference = prepare_ball_geometry(clip, pinned, "fixture-code")
    prepared = read_prepared_geometry(clip, reference)
    assert prepared.camera_sides == {"cam0": -1, "cam1": -1, "cam2": 1}
    assert prepared.provenance["ball_observations_digest"] == (
        side.clips[source.clip_id].observations_digest
    )

    descriptor = store.descriptor(reference)
    geometry = prepared.alignment
    for inconsistent in (
        replace(geometry, camera_ids=geometry.camera_ids[::-1]),
        replace(geometry, view_half_turns=(False, False, False)),
        replace(
            geometry,
            cameras=(
                replace(
                    geometry.cameras[0], translation=geometry.cameras[0].translation + 1
                ),
                *geometry.cameras[1:],
            ),
        ),
    ):
        wrong = store.publish(
            SHARED_ALIGNMENT_NODE,
            CameraAlignmentOutput(inconsistent),
            ArtifactCodec(CameraAlignmentOutput),
            schema=reference.schema,
            version=reference.version,
            identity=descriptor["identity"],
            dependencies={"calibration": prepared.calibration},
            provenance=descriptor["provenance"],
            adopt=False,
        )
        with pytest.raises(ValueError, match="camera order, orientation or matrices"):
            read_prepared_geometry(clip, wrong)

    truth = np.array([0.35, 0.95, 1.3])
    streams = {}
    for i, camera in enumerate(prepared.alignment.cameras):
        pixel, front = camera.project(truth)
        assert front
        streams[camera.camera_id] = {
            "input_file": f"{camera.camera_id}.mp4",
            "source": None,
            "target": None,
            "metadata": None,
            "frames": [
                {
                    "frame": frame,
                    "xy": pixel.tolist()
                    if i == 0 or frame < source.num_frames - 1
                    else [-1, -1],
                    "state": ("observed", "estimated", "candidate_supported")[i],
                    "reported_visibility": False,
                    "confidence": None,
                    "support_frames": None,
                    "time_seconds": None,
                    "pts": None,
                    "occlusion": None,
                    "break_before": None,
                    "notes": None,
                }
                for frame in range(source.num_frames)
            ],
        }
    positions = match.ball_positions_json(clip.inputs.record.clip_name)
    document = {
        "schema_version": 1,
        "clip_id": source.clip_id,
        "created_by": "fixture",
        "coordinate_system": "native_pixels_top_left",
        "width": source.size[0],
        "height": source.size[1],
        "fps": source.fps,
        "num_frames": source.num_frames,
        "cameras": streams,
    }
    before = ScenePointers.read(root)
    assert before.annotation is None
    old_refs = store.references()
    hardlinked = tmp_path / "hardlinked-scene.json"
    hardlinked.hardlink_to(store.index_path)

    # The second view lags by half a frame, so its last positions have no successor.
    last = source.num_frames - 1
    clock = ClipClock(
        {
            "status": "applied",
            "offset_sec": [0.0, 0.5 / source.fps, 0.0],
            "rate": [0.0, 0.0, 0.0],
            "timing": {
                "num_frames": source.num_frames,
                "fps": source.fps,
                "global_start_sec": 0.0,
                "cameras": [
                    {
                        "camera_id": camera,
                        "offset_sec": 0.0,
                        "source_fps": source.fps,
                        "source_frame_start": 0,
                        "source_frame_end": last,
                    }
                    for camera in source.camera_ids
                ],
            },
        }
    )

    def publish():
        return update_clip(clip, positions, prepared, clock, "fixture-code")

    write_json_atomic(
        positions, {**document, "metadata": {"camera_geometry_sha256": "0" * 64}}
    )
    with pytest.raises(ValueError, match="Ball annotation disagrees"):
        publish()
    assert ScenePointers.read(root) == before
    assert not (root / "components/external_ball_positions").exists()
    write_json_atomic(
        positions,
        {**document, "metadata": {"camera_geometry_sha256": reference.sha256}},
    )

    replace_text = scene_pointers._replace_text

    def interrupt_annotation(path, content):
        if path.name == "annotation.json":
            raise OSError("simulated stop after index rename")
        replace_text(path, content)

    def assert_recovery_needed() -> None:
        message = r"pending .*updates/external_ball/.*match_pipeline"
        with pytest.raises(ScenePointerUpdateError, match=message):
            indexed_scene_path(store.index_path)
        with pytest.raises(ScenePointerUpdateError, match=message):
            read_published_scene(clip.inputs.clip_dir)
        with pytest.raises(ScenePointerUpdateError, match=message):
            completed_annotation(clip.inputs, {"schema": "fixture"})

    with monkeypatch.context() as patch:
        patch.setattr(scene_pointers, "_replace_text", interrupt_annotation)
        with pytest.raises(OSError, match="simulated stop"):
            publish()
    interrupted = ScenePointers.read(root)
    assert interrupted.scene != before.scene
    assert interrupted.annotation is None
    assert_recovery_needed()

    resumed = read_prepared_geometry(clip, reference)
    assert resumed.reference == prepared.reference
    report = publish()
    assert report["reused_publication"]
    after = ScenePointers.read(root)
    marker = after.marker()
    assert marker is not None
    path = annotation_scene_path(root, marker)
    assert indexed_scene_path(store.index_path) == path
    scene = read_published_scene(clip.inputs.clip_dir)
    assert scene.schema_version == marker["scene_schema_version"] == 2
    assert report["valid_3d"] == source.num_frames - 1
    np.testing.assert_allclose(scene.ball_3d[0], truth, atol=2e-5)
    # The scene keeps each view's own pixels while the 3D uses the common time.
    assert scene.ball_vis[1, last - 1] and not scene.ball_vis[1, last]
    ball = store.load(
        store.active("ball_triangulation"), ArtifactCodec(BallReconstructionResult)
    )
    np.testing.assert_array_equal(
        ball.trajectory.inliers[:, [0, last - 1]], [[True, True], [True, False], [True, True]]
    )
    assert scene.metadata["external_ball"]["camera_clock"] == clock.document
    assert scene.ball_rejection_code[-1] == 1
    assert not scene.ball_3d_valid[-1]
    assert scene.metadata["external_ball"]["status_codes"][1][0] == 3
    assert (
        scene.metadata["external_ball"]["geometry_provenance"]["origin"]
        == SHARED_GEOMETRY
    )
    assert scene.metadata["player_reconstruction"] == {
        "status": "deferred_to_multiview_tracking"
    }
    review = Review(store.index_path, tmp_path / "gallery")
    shown = {
        node: dict(review.render(node)[1])
        for node in (POSITIONS_NODE, SHARED_ALIGNMENT_NODE, TRIANGULATION_NODE)
    }
    assert shown[POSITIONS_NODE]["cam1"] == f"estimated {source.num_frames}, no position 0"
    assert shown[SHARED_ALIGNMENT_NODE]["aligned cameras"] == "cam0, cam1, cam2"
    assert shown[TRIANGULATION_NODE]["valid frames"] == (
        f"{source.num_frames - 1}/{source.num_frames}"
    )
    assert not scene.player_valid.any() and scene.player_position.shape[0] == 0
    assert not (root / "failure.json").exists()

    for node, ref in old_refs.items():
        if node.startswith(("ball_points/", "ball_detection/")):
            assert store.active(node) is None
            assert (root / ref.path).is_file()
        else:
            assert store.active(node) == ref
    assert hardlinked.read_text() == before.scene

    with monkeypatch.context() as patch:
        patch.setattr(scene_pointers, "_replace_text", interrupt_annotation)
        with pytest.raises(OSError, match="simulated stop"):
            restore_publication(root)
    assert ScenePointers.read(root) == ScenePointers(before.scene, after.annotation)
    assert_recovery_needed()
    assert restore_publication(root)
    assert ScenePointers.read(root) == before
    with pytest.raises(FileNotFoundError, match="annotation.json"):
        read_published_scene(clip.inputs.clip_dir)
    np.testing.assert_array_equal(load_scene_result(path).ball_3d, scene.ball_3d)
