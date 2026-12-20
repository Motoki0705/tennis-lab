"""The component gallery renders a declared store read-only, in declared component order."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.visualization.review.gallery import Review
from tests.support.tennis_scene.visualization.review.gallery_fixtures import (
    gallery_store as gallery_store,
)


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
