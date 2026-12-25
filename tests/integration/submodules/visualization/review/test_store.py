from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from src.submodules.visualization.review.store import PoseReviewStore
from src.tennis_scene.pipeline.components.people.pose_estimation import (
    PoseEstimationModule,
)
from src.utils.checksum import dual_sha256
from tests.support.tennis_scene.match_store import move_into_match
from tests.unit.submodules.visualization.review.conftest import (
    publish_payload,
    replace_payload,
)
from tests.unit.submodules.visualization.review.conftest import snapshot as snapshot


def add_tracked_people(root: Path, person: int) -> None:
    """Add the node with which a multi-view match names its people."""
    observed = np.array([[[True], [False], [True], [True], [True]]])
    skeleton: dict[str, np.ndarray] = {"positions": np.full((1, 5, 17, 3), 2.5, np.float32), "valid": np.ones((1, 5, 17), bool), "reasons": np.zeros((1, 5, 17), np.uint8)}
    raw = {"camera_ids": ["cam0"], "size": [100, 80], "fps": 30.0, "uv_px": np.full((1, 5, 1, 17, 2), 40, np.float32), "confidence": np.full((1, 5, 1, 17), .9, np.float32), "observed": observed, "local_track_ids": np.array([[person]], np.int64), "boxes_xys": np.full((1, 5, 1, 3), 25, np.float32)}
    people = {"raw": raw, "grouped": {"identities": np.array([person], np.int64)}, "skeleton": skeleton}
    document: dict[str, Any] = json.loads((root / "scene.json").read_text())
    document["artifacts"]["multiview_scene_inputs"] = publish_payload(root, "multiview_scene_inputs", "multiview_scene_inputs", 1, {"people": people}, {})
    (root / "scene.json").write_text(json.dumps(document))


def test_multiview_people_come_from_3d_tracking_and_not_from_the_camera_association(snapshot: Path) -> None:
    replace_payload(snapshot, "player_association", lambda value: {**value, "player_ids": np.full_like(value["player_ids"], 3)})
    with pytest.raises(ValueError, match="placement rows"):
        PoseReviewStore(snapshot)
    add_tracked_people(snapshot, 7)
    store = PoseReviewStore(snapshot)
    assert store.metadata()["people"] == [7] and store.metadata()["identity_policy"] == "multiview_3d_tracking"
    frame = store.frame(7, "cam0", 0)
    assert frame["observation"]["joints"][0] == pytest.approx([40, 40, .9]) and frame["observation"]["box"] == [25, 25, 25]
    assert frame["joints_3d"][0] == [2.5, 2.5, 2.5] and frame["placement"]["root_valid"]
    assert store.timeline(7, "cam0")["observed"] == [True, False, True, True, True]


def test_recovered_body_outside_the_tracked_people_is_rejected(snapshot: Path) -> None:
    add_tracked_people(snapshot, 5)
    with pytest.raises(ValueError, match="not among the tracked people"):
        PoseReviewStore(snapshot)


def test_published_match_store_shows_its_own_images(snapshot: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    document = json.loads((snapshot / "scene.json").read_text())
    video = document["source"]["videos"][0]
    path = tmp_path_factory.mktemp("media") / "cam0.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 30, (100, 80))
    for _ in range(5):
        writer.write(np.zeros((80, 100, 3), np.uint8))
    writer.release()
    video.update(path=str(path), sha256=dual_sha256(path))
    (snapshot / "scene.json").write_text(json.dumps(document))
    store = PoseReviewStore(move_into_match(snapshot, tmp_path_factory.mktemp("published") / "match_001"))
    assert store.metadata()["cameras"][0]["media"] == "available"
    assert store.image("cam0", 2).startswith(b"\xff\xd8")


def test_unsampled_frame_keeps_dense_placement_and_does_not_use_nearest_input(snapshot: Path) -> None:
    store = PoseReviewStore(snapshot)
    frame = store.frame(7, "cam0", 1)
    assert frame["request"] is None and frame["parameters"] is None
    assert frame["request_camera"] == "cam0"
    assert frame["placement"]["smpl_valid"] is True
    assert len(frame["vertices"]) == 6890
    assert frame["seconds"] == 1 / 30
    assert store.frame(7, "cam0", 0)["parameters"] is not None


def test_invalid_mask_hides_numerical_coordinates_and_mesh_but_keeps_valid_joints(snapshot: Path) -> None:
    frame = PoseReviewStore(snapshot).frame(7, "cam0", 3)
    assert frame["vertices"] is None
    assert frame["placement"]["position"] is None
    assert frame["placement"]["yaw"] is None
    assert frame["placement"]["reprojection_px"] is None
    assert frame["placement"]["reason"] == "INSUFFICIENT_JOINTS"
    assert frame["joints_3d"][10] is None
    assert frame["joint_reasons_3d"][10] == 1
    assert sum(j is not None for j in frame["joints_3d"]) == 16


def test_observed_mask_and_per_frame_identity_are_authoritative(snapshot: Path) -> None:
    store = PoseReviewStore(snapshot)
    assert store.frame(7, "cam0", 2)["observation"]["state"] == "unobserved"
    assert store.frame(7, "cam0", 4)["observation"]["state"] == "unobserved"
    frame = store.frame(7, "cam0", 0)
    assert frame["observation"]["track_id"] == 42
    assert frame["observation"]["joints"][10][2] == pytest.approx(.1)
    assert store.metadata()["identity_policy"] == "per_frame_v3"
    assert frame["observations_by_camera"]["cam0"]["state"] == "observed"
    assert store.metadata()["triangulation_rejection_codes"]["1"] == "INSUFFICIENT_VIEWS"


def test_historical_v2_identity_is_explicit_and_not_upgraded_silently(snapshot: Path) -> None:
    def historical(value: dict[str, object]) -> dict[str, object]:
        value["player_ids"] = np.array([[7]], np.int64)
        return value
    replace_payload(snapshot, "player_association", historical, version=2)
    store = PoseReviewStore(snapshot)
    assert store.metadata()["identity_policy"] == "historical_static_v2"
    assert store.frame(7, "cam0", 4)["observation"]["state"] == "observed"


def test_missing_rgb_and_optional_artifact_are_explicit(snapshot: Path) -> None:
    index = snapshot / "scene.json"
    document = json.loads(index.read_text())
    del document["artifacts"]["player_triangulation"]
    index.write_text(json.dumps(document))
    store = PoseReviewStore(snapshot)
    assert store.metadata()["cameras"][0]["media"] == "missing"
    assert store.frame(7, "cam0", 0)["joints_3d"] is None
    with pytest.raises(FileNotFoundError, match="RGB"):
        store.image("cam0", 0)


def test_timeline_does_not_bridge_rejected_frames(snapshot: Path) -> None:
    timeline = PoseReviewStore(snapshot).timeline(7, "cam0")
    assert timeline["observed"] == [True, True, False, True, False]
    assert timeline["sampled"] == [True, False, True, False, True]
    assert timeline["mesh"] == [True, True, True, False, True]


def test_corrupt_array_stops_instead_of_displaying_it(snapshot: Path) -> None:
    array = next((snapshot / "gvhmr").glob("*.npy"))
    with array.open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        PoseReviewStore(snapshot)


def test_unknown_body_parameters_version_is_rejected(snapshot: Path) -> None:
    replace_payload(snapshot, 'gvhmr', lambda value: value, version=3)
    with pytest.raises(ValueError, match='Unsupported gvhmr: body_parameters v3'):
        PoseReviewStore(snapshot)


def test_changed_snapshot_stops_before_serving_another_frame(snapshot: Path) -> None:
    store = PoseReviewStore(snapshot)
    index = snapshot / "scene.json"
    index.write_text(index.read_text() + " ")
    with pytest.raises(ValueError, match="snapshot changed"):
        store.frame(7, "cam0", 1)


def test_superseded_input_is_not_paired_with_current_body(snapshot: Path) -> None:
    index = snapshot / "scene.json"
    document = json.loads(index.read_text())
    del document["artifacts"]["body_view_selection"]
    index.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="superseded"):
        PoseReviewStore(snapshot)


def test_superseded_ancestor_outside_displayed_families_is_rejected(snapshot: Path) -> None:
    from src.utils.checksum import dual_sha256

    index = snapshot / "scene.json"
    document = json.loads(index.read_text())
    path = snapshot / "calibration.json"
    descriptor = {"node": "court_calibration", "artifact_id": "calibration", "output_schema": "local_court_calibration", "output_version": 1, "source_sha256": "a" * 64, "dependencies": {"old_court": {"artifact_id": "no-longer-adopted"}}}
    path.write_text(json.dumps(descriptor))
    reference = {"artifact_id": "calibration", "schema": "local_court_calibration", "version": 1, "path": path.name, "sha256": dual_sha256(path)}
    document["artifacts"]["court_calibration"] = reference
    selected = document["artifacts"]["body_view_selection"]
    selected_path = snapshot / selected["path"]
    selected_descriptor = json.loads(selected_path.read_text())
    selected_descriptor["dependencies"]["calibration"] = reference
    selected_path.write_text(json.dumps(selected_descriptor))
    selected["sha256"] = dual_sha256(selected_path)
    gvhmr = document["artifacts"]["gvhmr"]
    gvhmr_path = snapshot / gvhmr["path"]
    gvhmr_descriptor = json.loads(gvhmr_path.read_text())
    gvhmr_descriptor["dependencies"]["selection"] = selected
    gvhmr_path.write_text(json.dumps(gvhmr_descriptor))
    gvhmr["sha256"] = dual_sha256(gvhmr_path)
    placement = document["artifacts"]["body_placement"]
    placement_path = snapshot / placement["path"]
    placement_descriptor = json.loads(placement_path.read_text())
    placement_descriptor["dependencies"]["recovered"] = gvhmr
    placement_path.write_text(json.dumps(placement_descriptor))
    placement["sha256"] = dual_sha256(placement_path)
    index.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="superseded"):
        PoseReviewStore(snapshot)


def test_frame_axis_mismatch_is_rejected(snapshot: Path) -> None:
    def wrong_axis(value: dict[str, object]) -> dict[str, object]:
        value["player_ids"] = np.array([[[7, 7]]], np.int64)
        return value
    replace_payload(snapshot, "player_association", wrong_axis)
    with pytest.raises(ValueError, match="frame axis"):
        PoseReviewStore(snapshot)


@pytest.mark.parametrize("person,camera,frame", [(8, "cam0", 0), (7, "unknown", 0), (7, "cam0", 5), (7, "cam0", -1)])
def test_invalid_selection_is_rejected(snapshot: Path, person: int, camera: str, frame: int) -> None:
    with pytest.raises(ValueError):
        PoseReviewStore(snapshot).frame(person, camera, frame)


@pytest.mark.parametrize('snapshot', [1, PoseEstimationModule.io.version, 99], indirect=True)
def test_historical_and_current_pose_producer_versions(snapshot: Path, request: pytest.FixtureRequest) -> None:
    version = request.node.callspec.params['snapshot']
    if version == 99:
        with pytest.raises(ValueError, match='Unsupported pose_estimation'):
            PoseReviewStore(snapshot)
    else:
        reader = PoseReviewStore(snapshot)
        assert reader.artifacts['pose_estimation/cam0']['version'] == version
        observation = reader.observation(7, 'cam0', 0)
        assert observation['state'] == 'observed' and observation['track_id'] == 42
        np.testing.assert_allclose(observation['joints'][0], [30., 30., .8])
