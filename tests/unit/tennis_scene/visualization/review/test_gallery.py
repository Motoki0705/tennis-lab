"""The component gallery renders a declared store read-only, in declared component order."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.tennis_scene.pipeline.contracts import (
    ClipSource,
    SourceVideo,
)
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.visualization.review.gallery import Review
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.io import json_value


@pytest.fixture
def gallery_store(tmp_path: Path) -> ClipStore:
    videos = tuple(
        SourceVideo(camera, tmp_path / f"{camera}.mp4", "a" * 64, 3, 30., 640, 360)
        for camera in ("cam0", "cam1", "cam2")
    )
    return ClipStore(tmp_path / "store", json_value(ClipSource("clip", videos)))


def test_gallery_verifies_descriptors_for_unsupported_people_artifacts(
    tmp_path: Path, gallery_store: ClipStore,
) -> None:
    store = gallery_store
    old_artifacts = {
        "person_pose_features/cam0": ("person_pose_features", 1),
        "person_appearance_features/cam0": ("person_appearance_features", 1),
        "person_appearance_features/cam1": ("person_appearance_features", 2),
        "person_appearance_features/cam2": ("person_appearance_features", 3),
        "person_tracking/cam0": ("person_tracks", 5),
        "person_tracking/cam1": ("person_tracks", 6),
        "player_selection/cam0": ("selected_player_tracks", 2),
        "pose_estimation/cam0": ("person_poses", 1),
        "gvhmr": ("body_parameters", 1),
    }
    for node, (schema, version) in old_artifacts.items():
        store.publish(
            node, {}, ArtifactCodec(dict), schema=schema, version=version,
            identity={"node": node}, dependencies={}, provenance={"origin": "component"},
        )

    output = tmp_path / "gallery"
    Review(store.index_path, output).build()
    components = json.loads((output / "manifest.json").read_text())["components"]
    for node, (schema, version) in old_artifacts.items():
        entry = components[node]
        assert entry["status"] == "unsupported"
        assert f"{schema} v{version}" in entry["reasons"][0]

    ref = store.references()["person_pose_features/cam0"]
    (store.root / ref.path).write_text("{}")
    with pytest.raises(ValueError, match="Component descriptor path/checksum mismatch"):
        Review(store.index_path, tmp_path / "tampered").build()


def test_gallery_keeps_association_card_with_unsupported_selection(
    tmp_path: Path, gallery_store: ClipStore,
) -> None:
    store = gallery_store
    cameras = ("cam0", "cam1", "cam2")
    origin = {"origin": "component"}
    views = [
        {
            "camera": {"camera_id": camera, "intrinsic": np.eye(3), "rotation": np.eye(3),
                       "translation": np.array([0., 0., 1.])},
            "rmse_px": 0., "frame_index": 0,
        }
        for camera in cameras
    ]
    calibration = store.publish(
        "court_calibration",
        {
            "calibration": {"views": views, "excluded": {}},
            "court": {"keypoints": np.zeros((3, 1, 14, 2)), "visibility": np.ones((3, 1, 14)),
                      "diagnostics": {"temporal_policy": "static_first_frame"}},
            "footpoint_polygons": dict.fromkeys(cameras),
            "reference_camera": "cam0",
        },
        ArtifactCodec(dict), schema="local_court_calibration", version=1,
        identity={}, dependencies={}, provenance=origin,
    )
    side = store.publish(
        "court_side",
        {"camera_ids": cameras, "view_half_turns": (False, False, False),
         "reference_camera": "cam0", "frames": 3, "margin": 1., "hypotheses": []},
        ArtifactCodec(dict), schema="court_side", version=3,
        identity={}, dependencies={"calibration": calibration}, provenance=origin,
    )
    selections = {
        f"tracks_{camera}": store.publish(
            f"player_selection/{camera}", {}, ArtifactCodec(dict),
            schema="selected_player_tracks", version=2, identity={"camera_id": camera},
            dependencies={"calibration": calibration}, provenance=origin,
        )
        for camera in cameras
    }
    store.publish(
        "player_association",
        {"camera_ids": cameras, "local_track_ids": np.arange(3, dtype=np.int32)[:, None],
         "player_ids": np.zeros((3, 1, 3), np.int32), "diagnostics": {}},
        ArtifactCodec(dict), schema="person_identities", version=3, identity={},
        dependencies={"calibration": calibration, "side": side, **selections}, provenance=origin,
    )

    output = tmp_path / "gallery"
    index = Review(store.index_path, output).build()
    components = json.loads((output / "manifest.json").read_text())["components"]
    association = components["player_association"]
    assert index.is_file()
    assert components["player_selection/cam0"]["status"] == "unsupported"
    assert association["status"] == "rendered"
    assert association["images"] == ["images/player_association_table.png"]
    assert (output / association["images"][0]).is_file()
    unavailable = association["details"]["ground-plane comparison"]
    assert unavailable.startswith("unavailable")
    assert "player_selection/cam0" in unavailable


@pytest.mark.parametrize("version", [4, 5])
def test_ball_points_gallery_renders_smoothing_and_reacquisition(
    monkeypatch: pytest.MonkeyPatch, version: int,
) -> None:
    node = "ball_points/cam0"
    review = Review.__new__(Review)
    review.references = {node: {"schema": "ball_points", "version": version}}
    labels: list[tuple[int, str]] = []
    frame = 0

    def capture_label(image: np.ndarray, label: str, position: tuple[int, int]) -> None:
        labels.append((frame, label))

    def render_movie(node: str, camera: str, draw: Callable[[np.ndarray, int], None]) -> None:
        nonlocal frame
        for frame in range(4):
            draw(np.zeros((32, 32, 3), np.uint8), frame)

    monkeypatch.setattr(review, "sheet", lambda *args: "ball_points.png")
    monkeypatch.setattr(review, "movie", render_movie)
    monkeypatch.setattr("src.tennis_scene.visualization.review.gallery._text", capture_label)
    observed = np.array([True, True, False, True])
    payload: dict[str, Any] = {
        "uv_px": np.array([[2., 3.], [4., 5.], [0., 0.], [8., 9.]]),
        "observed": observed,
        "confidence": np.array([.8, .9, 0., .7]),
        "smoothing": {
            "source_observed": observed,
            "rejected": np.zeros(4, bool),
            "interpolated": ~observed,
            "smoothed": np.array([False, True, False, True]),
            "restored_turn": np.zeros(4, bool),
        },
    }
    if version == 5:
        payload["selection"] = {
            "method": "wasb", "reselected": np.zeros(4, bool),
            "track_start": np.array([True, False, False, True]),
        }
    descriptor = {"artifact_id": "a" * 64, "provenance": {"origin": "component"}}
    monkeypatch.setattr(StoreReader, "payload", lambda self, node: (payload, descriptor))

    _, details = review.render(node)

    details_by_name = dict(details)
    assert details_by_name["observed frames"] == "3"
    assert details_by_name["interpolated"] == "1"
    assert details_by_name["smoothed"] == "2"
    assert [index for index, label in labels if label == "track reacquired"] == ([3] if version == 5 else [])
    assert details_by_name.get("reacquired frames") == ("1" if version == 5 else None)


def test_gallery_renderers_keep_gaps_on_the_source_frame_axis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    review = Review.__new__(Review)
    review.output, review.frame_count = tmp_path, 5
    captured: dict[str, list[np.ndarray]] = {}
    def capture(path: Path, draw: Callable[[Any], None], **kwargs: Any) -> str:
        fig, ax = plt.subplots()
        try:
            draw(ax)
            captured[path.name] = [np.asarray(line.get_xydata()) for line in ax.lines]
        finally:
            plt.close(fig)
        return path.name
    monkeypatch.setattr("src.tennis_scene.visualization.review.gallery._save_plot", capture)
    valid = np.array([True, True, False, True, False])
    position = np.array([[0., 0., 0.], [1., 1., 1.], [0., 0., 0.], [3., 3., 3.], [0., 0., 0.]])
    review.render_ball_triangulation("ball_triangulation", "", {"ball": {"status": "partial", "trajectory": {
        "positions": position, "valid": valid, "inliers": np.tile(valid, (3, 1)),
    }}})
    review.render_body_placement("body_placement", "", {"players": {"position": position[None], "yaw": np.zeros((1, 5)),
        "root_valid": valid[None], "heading_valid": valid[None], "smpl_valid": np.zeros((1, 5), bool), "vertices_local": None}})
    review.render_scene_assembly("scene_assembly", "", {"player_position": position[None], "player_valid": valid[None],
        "ball_3d": position, "ball_3d_valid": valid, "metadata": {"status": "partial"}})
    features: np.ndarray = np.zeros((4, 1024), np.float32)
    features[:, 0] = [3, 4, 6, 8]
    _, details = review.render_hmr2_features("hmr2_features", "", {"clip_id": "clip-a", "bodies": [
        {"person_id": 9, "camera_id": "cam1", "segments": [
            {"segment_index": 0, "source_frames": np.array([1, 4]), "features": features[:2]},
            {"segment_index": 1, "source_frames": np.array([9, 12]), "features": features[2:]},
        ]},
    ]})
    assert dict(details) == {"clip": "clip-a", "player 9": "cam1; 2 segments; 4 feature frames"}
    norms = captured["hmr2_feature_norms.png"]
    assert len(norms) == 2  # No line joins the two independent temporal segments.
    np.testing.assert_array_equal(norms[0], [[1, 3], [4, 4]])
    np.testing.assert_array_equal(norms[1], [[9, 6], [12, 8]])
    height = captured["ball_triangulation_height.png"][0]
    assert height[:, 0].tolist() == list(range(5))
    assert np.isnan(height[~valid, 1]).all()
    for name in ("body_placement_topdown.png", "scene_assembly_topdown.png"):
        trajectory = captured[name][-1]
        assert trajectory.shape == (5, 2)
        assert np.isnan(trajectory[~valid]).all()
        assert trajectory[0].tolist() == [0., 0.]
