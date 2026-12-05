"""Confirmed-data imports require declared load-only nodes and adopted inputs."""

from pathlib import Path

import pytest

from src.tennis_scene.pipeline.imports.publish import bind_import
from src.tennis_scene.pipeline.orchestration.source import build_clip_source
from src.tennis_scene.pipeline.recipes.standard import standard_definition
from src.tennis_scene.pipeline.runtime.execution_plan import ComponentNode
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.utils.io import json_value
from tests.unit.tennis_scene.pipeline.test_auto_pipeline import (
    TrackIdentities,
    camera_stages,
    inputs,
    materialize_assets,
    patch_video_probe,
    runtime,
)

CAMERAS = ("cam0", "cam1", "cam2")


def _import_nodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, overrides: tuple[str, ...] = (),
) -> tuple[ClipStore, tuple[ComponentNode, ...]]:
    cfg = runtime(tmp_path, overrides=overrides)
    assert cfg.ball_detection is not None
    materialize_assets([cfg.ball_detection.checkpoint], tmp_path)
    stages = {
        name: stage for name, stage in camera_stages(*inputs()).items()
        if not name.startswith("ball_detection/")
    }
    stages["player_association"] = TrackIdentities(CAMERAS)
    source = build_clip_source(patch_video_probe(tmp_path, monkeypatch), CAMERAS)
    store = ClipStore(tmp_path / "store", json_value(source))
    return store, standard_definition(cfg, source, code_identity="test", overrides=stages)


def test_imports_require_a_load_only_node_and_adopted_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, nodes = _import_nodes(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="load-only"):
        bind_import(nodes, "ball_detection/cam0", store)
    with pytest.raises(ValueError, match="load-only"):
        bind_import(nodes, "player_association", store)
    with pytest.raises(ValueError, match="load-only"):
        bind_import(nodes, "court_side", store)
    loaded = tmp_path / "loaded"
    loaded.mkdir()
    store, nodes = _import_nodes(loaded, monkeypatch, overrides=("execution.court_side=load",))
    with pytest.raises(FileNotFoundError, match="court_calibration"):
        bind_import(nodes, "court_side", store)
    with pytest.raises(ValueError, match="Unknown import target"):
        bind_import(nodes, "person_reid", store)
