from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.tennis_scene.pipeline.contracts import (
    STANDARD_COMPONENTS,
)
from src.tennis_scene.visualization.review.gallery import RENDERERS, Review
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.checksum import dual_sha256
from src.utils.configuration import PathRole
from src.utils.video import VideoInfo
from tests.unit.tennis_scene.pipeline.test_auto_pipeline import setup_pipeline


def test_gallery_renders_every_declared_component_without_writing_the_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline, paths, _ = setup_pipeline(tmp_path, monkeypatch)
    pipeline.run(paths, video_role=PathRole.DATA, camera_ids=("cam0", "cam1", "cam2"), store_root=tmp_path / "store")
    runner = pipeline.last_runner
    assert runner is not None
    # Every renderer understands exactly what its component declares.
    for name, node in runner.nodes.items():
        schema, version, _ = RENDERERS[name.split("/")[0]]
        versions = (version,) if isinstance(version, int) else version
        assert schema == node.io.output_schema and node.io.version in versions, name
    assert set(RENDERERS) == set(STANDARD_COMPONENTS)

    monkeypatch.setattr(Review, "frame", lambda self, camera, index: np.zeros((720, 1280, 3), np.uint8))
    monkeypatch.setattr("src.tennis_scene.visualization.review.snapshot.probe_video_info", lambda _: VideoInfo(30., 1280, 720, 24))
    store = tmp_path / "store"
    before = {path: dual_sha256(path) for path in store.rglob("*") if path.is_file() and path.name != ".scene.lock"}
    reader = StoreReader(store / "scene.json")
    for node in reader.references:
        assert reader.stale_dependencies(node) == ()
        payload, descriptor = reader.payload(node)
        assert isinstance(payload, dict)
        assert descriptor == reader.descriptor(node)
    assert not (tmp_path / "gallery").exists()
    assert before == {path: dual_sha256(path) for path in store.rglob("*") if path.is_file() and path.name != ".scene.lock"}
    index = Review(store / "scene.json", tmp_path / "gallery").build()
    after = {path: dual_sha256(path) for path in store.rglob("*") if path.is_file() and path.name != ".scene.lock"}
    assert before == after

    manifest = json.loads((tmp_path / "gallery/manifest.json").read_text())
    names = list(manifest["components"])
    assert [n.split("/")[0] for n in names] == sorted((n.split("/")[0] for n in names), key=STANDARD_COMPONENTS.index)
    assert {entry["status"] for entry in manifest["components"].values()} == {"rendered"}
    assert manifest["components"]["player_association"]["details"]["origin"] == "component"
    assert "images/player_association_ground_distance.png" in manifest["components"]["player_association"]["images"]
    assert "player 0" in manifest["components"]["player_selection/cam0"]["details"]["track 0 player"]
    assert index.read_text().count("<section") == len(names) + 2
    snapshot = json.loads((tmp_path / "gallery/review.json").read_text())
    assert snapshot["export"]["status"] == "verified"
    assert snapshot["scene"]["arrays"]["ball_3d_valid"] == [True] * 24
    assert snapshot["sources"][0]["checksum_verified"]


def test_gallery_is_written_outside_the_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline, paths, _ = setup_pipeline(tmp_path, monkeypatch)
    pipeline.run(paths, video_role=PathRole.DATA, camera_ids=("cam0", "cam1", "cam2"), store_root=tmp_path / "store")
    with pytest.raises(ValueError, match="outside the component store"):
        Review(tmp_path / "store/scene.json", tmp_path / "store/gallery")
