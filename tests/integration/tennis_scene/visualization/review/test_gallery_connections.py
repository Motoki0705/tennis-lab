from __future__ import annotations

import json
from pathlib import Path

import numpy as np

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
