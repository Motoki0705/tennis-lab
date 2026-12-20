from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pytest

from src.tasks.ball_refiner_3d.post_training.labels import Annotations
from src.tennis_scene.archive import load_scene_result, save_scene_result
from src.tennis_scene.ball_event_labels import EventSource
from src.tennis_scene.schema import SceneResult
from tests.support.tennis_scene.scene_result_v5_fixtures import _v5_with_prediction
from tests.support.tennis_scene.scene_result_v5_fixtures import v5_scene as v5_scene
from tests.unit.tennis_scene.conftest import four_player_v4 as four_player_v4
from tests.unit.tennis_scene.conftest import v2_scene as v2_scene
from tests.unit.tennis_scene.conftest import v4_scene as v4_scene


def test_v5_round_trip_resolves_by_frame_and_keeps_detailed_events(
    tmp_path: Path, v5_scene: SceneResult,
) -> None:
    path = tmp_path / "scene.npz"
    save_scene_result(v5_scene, path)
    scene = load_scene_result(path)
    assert scene.schema_version == 5 and scene.metadata == v5_scene.metadata
    np.testing.assert_array_equal(scene.player_track_ids, [21, 7, 15, 43])
    np.testing.assert_array_equal(scene.player_identity_status, [0, 3, 1, 2])
    np.testing.assert_array_equal(scene.player_global_id_index, [1, -1, -1, -1])
    np.testing.assert_array_equal(
        scene.player_frame_global_id_index,
        [[1, 1, 1], [3, -1, 1], [-1, -1, -1], [-1, -1, -1]],
    )
    assert np.signbit(scene.player_position[0, 0, 0])
    np.testing.assert_array_equal(scene.player_position[1, 0], [3.0, -2.0, 0.5])
    annotations = Annotations.from_scene(scene)
    assert [e.subtype for e in annotations.events] == ["serve_overhead", "bounce", "service_let"]
    assert annotations.unknown_frames == (2,)
    np.testing.assert_array_equal(annotations.coverage, [True, True, False])


@pytest.mark.parametrize("source", ["rule", "refiner"])
def test_v5_roundtrip_prediction_keeps_identity_annotation_independent(
    tmp_path: Path, v5_scene: SceneResult, source: EventSource,
) -> None:
    expected = _v5_with_prediction(v5_scene, source)
    path = tmp_path / "v5.npz"
    save_scene_result(expected, path)
    result = load_scene_result(path)
    assert result.metadata == expected.metadata
    assert result.metadata["ball_events"]["version"] == 1
    assert result.metadata["player_identities"]["source"] == "annotation"
    np.testing.assert_array_equal(result.ball_event_kind, np.array([0, 2], np.uint8), strict=True)
    np.testing.assert_array_equal(result.ball_event_score, np.array([.7, .2], np.float32), strict=True)
    np.testing.assert_array_equal(result.player_track_ids, [21, 7, 15, 43])
    with pytest.raises(ValueError, match="requires v3, v4 or v5 human event annotations"):
        Annotations.from_scene(result)


@pytest.mark.parametrize(("source", "changes"), [
    ("annotation", {"version": 1}),
    ("rule", {"version": 2}),
    ("refiner", {"version": 2}),
    ("rule", {"version": True}),
    ("rule", {"classes": ["bounce", "shot", "net"]}),
    ("refiner", {"subtypes": [None, "other", "net_fault", "let_cord", "smash", "volley", "groundstroke", "serve"]}),
])
def test_v5_load_rejects_inconsistent_event_format_metadata(
    tmp_path: Path, v5_scene: SceneResult, source: EventSource, changes: dict[str, Any],
) -> None:
    scene = v5_scene if source == "annotation" else _v5_with_prediction(v5_scene, source)
    path = tmp_path / "v5.npz"
    save_scene_result(scene, path)
    scene.metadata["ball_events"].update(changes)
    path.with_suffix(".metadata.json").write_text(json.dumps(scene.metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid ball-event version, provenance or enum order"):
        load_scene_result(path)


@pytest.mark.parametrize("identities", [None, {"version": 1}])
def test_v4_save_and_load_reject_reserved_identity_metadata(
    tmp_path: Path, v4_scene: SceneResult, identities: object,
) -> None:
    path = tmp_path / "v4.npz"
    save_scene_result(v4_scene, path)
    v4_scene.metadata["player_identities"] = identities
    with pytest.raises(ValueError, match="Player identity metadata .* require SceneResult v5"):
        save_scene_result(v4_scene, tmp_path / "invalid.npz")
    path.with_suffix(".metadata.json").write_text(json.dumps(v4_scene.metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="Player identity metadata .* require SceneResult v5"):
        load_scene_result(path)


@pytest.mark.parametrize(
    ("column", "dtype"),
    [("player_track_ids", "int64"), ("player_identity_score", "float64"),
     ("player_frame_global_id_index", None), ("ball_event_subtype", None)],
)
def test_v5_load_rejects_wrong_raw_types_and_missing_columns(
    tmp_path: Path, v5_scene: SceneResult, column: str, dtype: str | None,
) -> None:
    path = tmp_path / "scene.npz"
    save_scene_result(v5_scene, path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    if dtype is None:
        del arrays[column]
    else:
        arrays[column] = arrays[column].astype(dtype)
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match=column):
        load_scene_result(path)


def test_v5_load_rejects_duplicate_array_names(tmp_path: Path, v5_scene: SceneResult) -> None:
    path = tmp_path / "scene.npz"
    save_scene_result(v5_scene, path)
    with ZipFile(path, "a") as archive, pytest.warns(UserWarning, match="Duplicate name"):
        member = "player_identity_status.npy"
        archive.writestr(member, archive.read(member))
    with pytest.raises(ValueError, match="duplicate array names"):
        load_scene_result(path)
