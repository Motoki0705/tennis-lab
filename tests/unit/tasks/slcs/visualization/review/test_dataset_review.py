"""SLCS review preserves canonical pseudo labels and rejects stale artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.tasks.slcs.data.annotation import load_slcs_annotation, slcs_annotation_dir
from src.tasks.slcs.visualization.review.dataset_service import SLCSDatasetReviewService
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from tests.support.tasks.slcs.review import clip_dir, published_scene
from tests.support.tasks.slcs.review import dataset as dataset
from tests.support.tasks.slcs.review import source_dataset as source_dataset
from tests.support.tennis_scene.annotations import publish_dataset_annotations


def test_catalog_is_lazy_and_groups_manifest_clips_by_video(dataset: Path) -> None:
    published_scene(dataset).unlink()
    service = SLCSDatasetReviewService(dataset)
    catalog = service.catalog()
    assert catalog["task"] == "slcs"
    assert [f["name"] for f in catalog["forms"]] == ["match_001", "match_002"]
    assert [f["scene_count"] for f in catalog["forms"]] == [1, 1]
    assert service.scenes("match_001")["scenes"] == ["clip_000"]
    selected = SLCSDatasetReviewService(dataset, video_ids=["match_002"])
    assert len(selected.catalog()["forms"]) == 1
    with pytest.raises(ValueError, match="Unknown video"):
        selected.scenes("match_001")
    with pytest.raises(ValueError, match="Unknown video"):
        SLCSDatasetReviewService(dataset, video_ids=["unknown"])


def test_mixed_payload_keeps_metres_yaw_order_and_label_gaps(dataset: Path) -> None:
    service = SLCSDatasetReviewService(dataset)
    payload = service.payload("match_001", "clip_000")
    document, data = payload.document, payload.binary
    assert document["fps"] == 30
    assert document["frame_count"] == 5
    assert document["units"] == "m"
    assert document["cameras"] == []
    assert document["source_camera_ids"] == ["cam0", "cam1", "cam2"]
    assert [entity["kind"] for entity in document["entities"]] == ["player", "ball"]
    assert document["quality"]["player_valid_frames"] == [4, 5]
    assert document["quality"]["ball_valid_frames"] == 4
    positions = np.frombuffer(data, dtype="<f4", count=30).reshape(2, 5, 3)
    np.testing.assert_allclose(positions[0, 0], [-1, -7, 0.9], atol=1e-6)
    np.testing.assert_allclose(positions[1, 0], [2, 6, 0.8], atol=1e-6)
    assert (positions[0, 1] == 0).all()
    heading = np.frombuffer(data, dtype="<f4", count=20, offset=120).reshape(2, 5, 2)
    np.testing.assert_allclose(heading[:, 0], [[-1, 0], [0, 1]], atol=1e-6)
    np.testing.assert_array_equal(heading[0, 1], [0, 0])
    presence = np.frombuffer(data, dtype=np.uint8, count=10, offset=200).reshape(2, 5)
    np.testing.assert_array_equal(presence[0], [1, 0, 1, 1, 1])
    # Ten mask bytes require two padding bytes before the float32 ball block.
    assert data[210:212] == b"\x00\x00"
    balls = np.frombuffer(data, dtype="<f4", count=15, offset=212).reshape(5, 3)
    np.testing.assert_allclose(balls[0], [1, 3, 2], atol=1e-6)
    np.testing.assert_array_equal(balls[2], [0, 0, 0])
    assert list(data[272:]) == [1, 1, 0, 1, 1]


def test_revision_follows_republication_and_rejects_stale_cached_buffer(dataset: Path) -> None:
    service = SLCSDatasetReviewService(dataset)
    first = service.scene("match_001", "clip_000")
    manifest = ClipManifest.load(clip_dir(dataset))
    scene = load_slcs_annotation(manifest)
    scene.player_yaw[0, 0] = 0.5
    publish_dataset_annotations(dataset, {manifest.clip_id: scene}, overwrite=True)
    with pytest.raises(RuntimeError, match="changed"):
        service.buffer("match_001", "clip_000", first["revision"])
    assert service.scene("match_001", "clip_000")["revision"] != first["revision"]


def test_tampered_export_is_rejected(dataset: Path) -> None:
    sidecar = published_scene(dataset).with_suffix(".metadata.json")
    sidecar.write_text(sidecar.read_text() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        SLCSDatasetReviewService(dataset).scene("match_001", "clip_000")


def test_manifest_digest_and_marker_shapes_are_validated(dataset: Path) -> None:
    marker = slcs_annotation_dir(clip_dir(dataset)) / "annotation.json"
    original = json.loads(marker.read_text())
    modified = {**original, "clip_manifest_sha256": "bad-digest"}
    marker.write_text(json.dumps(modified))
    service = SLCSDatasetReviewService(dataset)
    with pytest.raises(ValueError, match="different clip.json"):
        service.scene("match_001", "clip_000")
    original["arrays"]["ball_3d"]["shape"] = [5, 99]
    marker.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="marker-recorded shape"):
        service.scene("match_001", "clip_000")


def test_symlink_escape_is_rejected(dataset: Path, tmp_path: Path) -> None:
    archive = published_scene(dataset)
    outside = tmp_path / "outside.npz"
    archive.rename(outside)
    archive.symlink_to(outside)
    service = SLCSDatasetReviewService(dataset)
    with pytest.raises(ValueError, match="escapes"):
        service.scene("match_001", "clip_000")
