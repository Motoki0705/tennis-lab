"""The saved detector and CLIP rows follow the selected tracks on both cameras."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonAppearanceFeaturesOutput,
    PersonPoseFeaturesOutput,
)
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.player_identity.remap_tracking import SelectedTrackRows
from src.tennis_scene.player_identity.saved_descriptors import (
    tracked_observation_descriptors,
)
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.io import json_value


def _store(
    directory: Path, *, bind_appearance: bool
) -> tuple[ClipSource, StoreReader, dict[str, Any]]:
    source = ClipSource(
        "video_000/clip_027",
        tuple(
            SourceVideo(
                f"cam{v}", directory / f"cam{v}.mp4", "a" * 64, 3, 60.0, 240, 180
            )
            for v in range(2)
        ),
    )
    store = ClipStore(directory, json_value(source))
    offsets = np.array([0, 2, 4, 6], np.int64)
    rows: NDArray[np.int64] = np.arange(6, dtype=np.int64)
    pins = {}
    for v, camera in enumerate(source.camera_ids):
        boxes = np.tile(
            np.array([[26, 18, 67, 151], [94, 18, 134, 151]], np.float32), (3, 1)
        )
        det = PersonDetectionOutput(
            camera, offsets, boxes, np.ones(6, np.float32), rows
        )
        det_node = f"person_detection/{camera}"
        det_ref = store.publish(
            det_node,
            det,
            ArtifactCodec(PersonDetectionOutput),
            schema="person_detections",
            version=2,
            identity={"camera": camera},
            dependencies={},
            provenance={},
        )
        joints: NDArray[np.float32] = np.full((6, 17, 3), 0.8, np.float32)
        joints[..., :2] = 34
        if v == 0:
            joints[3, :, 2] = 0.05
        pose_node = f"person_pose_features/{camera}"
        pose_ref = store.publish(
            pose_node,
            PersonPoseFeaturesOutput(camera, offsets, rows, joints, "b" * 64, "c" * 64),
            ArtifactCodec(PersonPoseFeaturesOutput),
            schema="person_pose_features",
            version=2,
            identity={"camera": camera},
            dependencies={"detections": det_ref},
            provenance={},
        )
        features: NDArray[np.float32] = np.zeros((6, 1280), np.float32)
        features[::2, 2 * v] = features[1::2, 2 * v + 1] = 1
        if v == 0:
            features[3] = 0
            features[3, 4] = 1
        store.publish(
            f"person_appearance_features/{camera}",
            PersonAppearanceFeaturesOutput(
                camera,
                offsets,
                rows,
                features,
                np.ones(6, bool),
                "clipreid_vitb16_market1501",
                "d" * 64,
                "e" * 64,
                np.zeros((3, 32), np.uint8),
            ),
            ArtifactCodec(PersonAppearanceFeaturesOutput),
            schema="person_appearance_features",
            version=4,
            identity={"camera": camera},
            dependencies={"detections": det_ref} if bind_appearance else {},
            provenance={},
        )
        pins.update({det_node: json_value(det_ref), pose_node: json_value(pose_ref)})
    return source, StoreReader(directory / "scene.json"), pins


def _tracks(source: ClipSource) -> SelectedTrackRows:
    return SelectedTrackRows(
        source.camera_ids,
        np.array([8, 19], np.int32),
        np.array([[[1, 3, 5], [0, -1, 4]], [[0, 2, 4], [1, 3, 5]]], np.int64),
        np.ones((2, 3), bool),
    )


def test_selected_reid_rows_use_camera_frame_and_pose_visibility(
    tmp_path: Path,
) -> None:
    source, store, pins = _store(tmp_path, bind_appearance=True)
    result, evidence = tracked_observation_descriptors(
        source,
        _tracks(source),
        store,
        pins,
        start_sec=41.0,
        tracking_sha256="1" * 64,
        visibility_threshold=0.15,
    )
    assert result.start_sec == 41.0
    np.testing.assert_array_equal(result.appearance.track_ids, [8, 19])
    np.testing.assert_array_equal(
        result.appearance.embeddings[:, :, 0, :5],
        np.eye(5, dtype=np.float32)[[[1, 2], [0, 3]]],
    )
    assert evidence["tracking_sha256"] == "1" * 64
    assert (
        evidence["cameras"]["cam1"]["person_appearance_features/cam1"]
        == (store.references["person_appearance_features/cam1"]["sha256"])
    )


@pytest.mark.parametrize("fault", ["detector_generation", "wrong_frame"])
def test_selected_reid_rows_require_pinned_detector_frame(
    tmp_path: Path, fault: str
) -> None:
    source, store, pins = _store(
        tmp_path, bind_appearance=fault != "detector_generation"
    )
    tracks = _tracks(source)
    if fault == "wrong_frame":
        tracks.source_rows[0, 0, 0] = 2
    with pytest.raises(ValueError, match="different detector generation|out of frame"):
        tracked_observation_descriptors(
            source,
            tracks,
            store,
            pins,
            start_sec=41.0,
            tracking_sha256="1" * 64,
            visibility_threshold=0.15,
        )
