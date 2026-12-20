from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.visualization.review.gallery import Review
from src.tennis_scene.visualization.review.store import StoreReader
from tests.support.tennis_scene.visualization.review.gallery_fixtures import (
    gallery_store as gallery_store,
)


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
