"""Tests for the canonical tennis-scene schema and NPZ archive boundary."""

from __future__ import annotations

import importlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import src.tennis_scene as tennis_scene_package
from src.tennis_scene.archive import load_scene_result, save_scene_result
from src.tennis_scene.schema import (
    SceneResult,
)


def test_load_rejects_missing_metadata_sidecar(tmp_path: Path) -> None:
    path = tmp_path / "scene.npz"
    np.savez_compressed(path, ignored=np.array([1]))

    with pytest.raises(FileNotFoundError, match="metadata sidecar"):
        load_scene_result(path)


def test_save_rejects_non_npz_path_without_writing(tmp_path: Path, v2_scene: SceneResult) -> None:
    path = tmp_path / "scene.data"

    with pytest.raises(ValueError, match="must use the .npz suffix"):
        save_scene_result(v2_scene, path)

    assert not path.exists()
    assert not (tmp_path / "scene.data.npz").exists()


def test_save_rejects_non_object_metadata_without_writing(tmp_path: Path, v2_scene: SceneResult) -> None:
    v2_scene.metadata = ["not", "an", "object"]  # type: ignore[assignment]
    path = tmp_path / "scene.npz"

    with pytest.raises(TypeError, match="metadata must be a dictionary"):
        save_scene_result(v2_scene, path)

    assert not path.exists()
    assert not path.with_suffix(".metadata.json").exists()


def test_save_rejects_non_json_metadata_without_writing(tmp_path: Path, v2_scene: SceneResult) -> None:
    v2_scene.metadata["invalid"] = object()
    path = tmp_path / "scene.npz"

    with pytest.raises(TypeError, match="not JSON serializable"):
        save_scene_result(v2_scene, path)

    assert not path.exists()
    assert not path.with_suffix(".metadata.json").exists()


def test_removed_tennis_scene_convenience_paths_fail_explicitly() -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("src.tennis_scene.io")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("src.tennis_scene.utils")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("src.tennis_scene.utils.transforms")
    assert not hasattr(tennis_scene_package, "SceneResult")
    assert not hasattr(SceneResult, "load")
    assert not hasattr(SceneResult, "save")


def test_shared_scene_directory_io_remains_available() -> None:
    scene_io = importlib.import_module("src.utils.data.scene_io")

    assert callable(scene_io.load_scene_payload)


def test_v2_save_rejects_inconsistent_validity(tmp_path: Path, v2_scene: SceneResult) -> None:
    v2_scene.player_valid = None
    path = tmp_path / "scene.npz"
    with pytest.raises(ValueError, match="player_valid must be boolean"):
        save_scene_result(v2_scene, path)
    assert not path.exists()
    assert not path.with_suffix(".metadata.json").exists()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"ball_event_in_point": np.array([True, True, True, True])}, "columns disagree"),
        ({"ball_event_subtype": np.array([11, 11, 8, 12], np.uint8)}, "subtype"),
        ({"ball_event_subtype": np.array([0, 11, 0, 12], np.uint8)}, "subtype"),
        ({"ball_event_subtype": np.array([0, 11, 8, 6], np.uint8)}, "subtype"),
        ({"ball_event_side": np.array([-1, 0, 0, 1], np.int8)}, "hitter side"),
    ],
)
def test_v4_rejects_in_point_or_incompatible_kind_subtype_pairs(
    overrides: dict[str, Any], message: str, tmp_path: Path, v4_scene: SceneResult,
) -> None:
    scene = v4_scene
    with pytest.raises(ValueError, match=message):
        save_scene_result(replace(scene, **overrides), tmp_path / "bad_v4.npz")


def test_v4_rejects_non_annotation_source(tmp_path: Path, v4_scene: SceneResult) -> None:
    scene = v4_scene
    scene.metadata["ball_events"]["source"] = "rule"
    with pytest.raises(ValueError, match="require source='annotation'"):
        save_scene_result(scene, tmp_path / "bad_source_v4.npz")
