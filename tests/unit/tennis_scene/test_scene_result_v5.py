"""Identity validation at the archive boundary and original-frame lookup."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pytest

from src.tennis_scene.archive import load_scene_result, save_scene_result
from src.tennis_scene.ball_event_labels import EventSource
from src.tennis_scene.player_identity_schema import (
    PLAYER_IDENTITY_FIELDS,
    validate_scene_player_identities,
)
from src.tennis_scene.schema import SceneResult, validate_scene_result_arrays
from tests.support.tennis_scene.scene_result_v5_fixtures import _v5_with_prediction
from tests.support.tennis_scene.scene_result_v5_fixtures import v5_scene as v5_scene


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


@pytest.mark.parametrize(("column", "value", "message"), [
    ("ball_event_score", None, "missing=.*ball_event_score"),
    ("ball_event_score", np.array([0.7, 0.2], np.float64), "ball_event_score .* float32"),
    ("ball_event_status", np.array([0, 1], np.uint8), "extra=.*ball_event_status"),
    ("ball_event_kind", np.array([0, 3], np.uint8), "Unknown ball-event kind"),
])
def test_v5_prediction_rejects_wrong_columns_without_converting_them(
    v5_scene: SceneResult, column: str, value: Any, message: str,
) -> None:
    scene = _v5_with_prediction(v5_scene, "rule")
    with pytest.raises(ValueError, match=message):
        validate_scene_result_arrays(replace(scene, **{column: value}))


@pytest.mark.parametrize("version", [1, 2, 3, 4])
def test_legacy_versions_cannot_carry_player_identity_fields(
    v2_scene: SceneResult, version: int,
) -> None:
    v2_scene.player_global_id_index = np.array([0], dtype=np.int32)
    with pytest.raises(ValueError, match="require SceneResult v5"):
        validate_scene_player_identities(v2_scene, version=version)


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


@pytest.mark.parametrize("field", PLAYER_IDENTITY_FIELDS)
def test_v5_requires_every_identity_array_on_save(v5_scene: SceneResult, field: str) -> None:
    setattr(v5_scene, field, None)
    with pytest.raises(ValueError, match=field):
        validate_scene_result_arrays(v5_scene)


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


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("player_identity_status", [0, 4, 1, 2], "Unknown player_identity_status"),
        ("player_global_id_index", [4, -1, -1, -1], "outside the registry"),
        ("player_global_id_index", [-1, -1, -1, -1], "accepted ID"),
        ("player_global_id_index", [1, 3, -1, -1], "mixed_track requires no global ID"),
        ("player_global_id_index", [1, -1, 3, -1], "unresolved requires no global ID"),
        ("player_global_id_index", [1, -1, -1, 3], "new_identity requires no global ID"),
        ("player_identity_score", [0, 0, np.nan, 0], "must be finite"),
        ("player_identity_margin", [np.inf, 0, 0, 0], "must be finite"),
        ("player_identity_margin", [1, 0, 0, 0], "margin_kind='none'"),
        ("player_identity_score", [0, 0, 0.1, 0], "annotation requires zero score"),
        ("player_frame_global_id_index", [[1], [3], [-1], [-1]], "must be int32"),
        ("player_frame_global_id_index", [[1, -1, 1], [3, -1, 1], [-1, -1, -1], [-1, -1, -1]], "accepted frame"),
        ("player_frame_global_id_index", [[1, 1, 1], [3, -1, 1], [-1, -1, -1], [-1, 3, -1]], "new_identity requires unassigned frames"),
    ],
)
def test_v5_rejects_inconsistent_numeric_columns(
    v5_scene: SceneResult, column: str, value: list[Any], message: str,
) -> None:
    setattr(v5_scene, column, np.array(value, dtype=getattr(v5_scene, column).dtype))
    with pytest.raises(ValueError, match=message):
        validate_scene_result_arrays(v5_scene)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("version", True), ("identity_scope", ""), ("source", "inference"),
        ("registry_version", 0), ("registry_ids", ["player_01", "player_01"]),
        ("statuses", ["mixed_track", "accepted", "new_identity", "unresolved"]),
        ("method", ""), ("margin_kind", "confidence"), ("links_manifest_sha256", "a" * 63),
        ("per_player", []),
    ],
)
def test_v5_rejects_invalid_metadata(
    v5_scene: SceneResult, key: str, value: object,
) -> None:
    v5_scene.metadata["player_identities"][key] = value
    with pytest.raises(ValueError, match=rf"player_identities\.{key}"):
        validate_scene_result_arrays(v5_scene)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("local_player_index", 7, "P axis"),
        ("player_track_id", 0, "player_track_ids"),
        ("status", "invalid", "valid status"),
        ("reason", "", "non-empty reason"),
        ("purity", "unknown", "accepted ID .* pure purity"),
        ("global_player_id", "player_01", "accepted ID and index"),
    ],
)
def test_v5_requires_per_player_metadata_to_match_the_arrays(
    v5_scene: SceneResult, key: str, value: object, message: str,
) -> None:
    v5_scene.metadata["player_identities"]["per_player"][0][key] = value
    with pytest.raises(ValueError, match=message):
        validate_scene_result_arrays(v5_scene)


def test_v5_rejects_metadata_status_disagreeing_with_the_array(v5_scene: SceneResult) -> None:
    v5_scene.metadata["player_identities"]["per_player"][2]["status"] = "new_identity"
    with pytest.raises(ValueError, match="requires a matching status"):
        validate_scene_result_arrays(v5_scene)


def test_v5_rejects_duplicate_accepted_id_even_with_unobserved_frames(v5_scene: SceneResult) -> None:
    assert v5_scene.player_global_id_index is not None
    assert v5_scene.player_identity_status is not None
    assert v5_scene.player_frame_global_id_index is not None
    assert v5_scene.player_observed is not None
    assert v5_scene.player_valid is not None
    assert v5_scene.player_kp_3d_vis is not None
    v5_scene.player_global_id_index[1] = 1
    v5_scene.player_identity_status[1] = 0
    v5_scene.player_frame_global_id_index[1] = 1
    v5_scene.player_observed[1] = v5_scene.player_valid[1] | v5_scene.player_kp_3d_vis[1].any(axis=1)
    v5_scene.metadata["player_identities"]["per_player"][1].update(
        status="accepted", global_player_id="player_02", purity="pure", frame_intervals=[],
    )
    with pytest.raises(ValueError, match="duplicate accepted global player ID"):
        validate_scene_result_arrays(v5_scene)


def test_v5_rejects_reused_track_id_with_distinct_accepted_ids(v5_scene: SceneResult) -> None:
    assert v5_scene.player_track_ids is not None
    assert v5_scene.player_global_id_index is not None
    assert v5_scene.player_identity_status is not None
    assert v5_scene.player_frame_global_id_index is not None
    v5_scene.player_track_ids[:2] = 3
    v5_scene.player_global_id_index[1] = 0
    v5_scene.player_identity_status[1] = 0
    v5_scene.player_frame_global_id_index[1] = 0
    players = v5_scene.metadata["player_identities"]["per_player"]
    players[0]["player_track_id"] = 3
    players[1].update(
        player_track_id=3, status="accepted", global_player_id="player_01",
        purity="pure", frame_intervals=[],
    )
    with pytest.raises(ValueError, match="player_track_ids must be unique"):
        validate_scene_result_arrays(v5_scene)


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"start_frame": 0}, "overlap"),
        ({"end_frame": 4}, "invalid interval"),
        ({"end_frame": 2}, "invalid interval"),
        ({"global_player_id": "outside"}, "invalid interval or ID"),
        ({"global_player_id": "player_04"}, "at least two players"),
        ({"start_frame": 1}, "frame indices disagree"),
    ],
)
def test_v5_requires_exact_mixed_intervals(
    v5_scene: SceneResult, patch: dict[str, Any], message: str,
) -> None:
    mixed = v5_scene.metadata["player_identities"]["per_player"][1]
    mixed["frame_intervals"][1].update(patch)
    with pytest.raises(ValueError, match=message):
        validate_scene_result_arrays(v5_scene)


def test_v5_auto_link_can_preserve_finite_scores_and_accepted_margin(v5_scene: SceneResult) -> None:
    metadata = v5_scene.metadata["player_identities"]
    assert v5_scene.player_identity_margin is not None
    assert v5_scene.player_identity_score is not None
    metadata.update(source="auto_link", margin_kind="swap_margin")
    v5_scene.player_identity_margin[0] = 0.05
    v5_scene.player_identity_score[:] = [0.9, 0, 0.71, 0.5]
    validate_scene_result_arrays(v5_scene)
    v5_scene.player_identity_margin[2] = 0.01
    with pytest.raises(ValueError, match="unresolved requires no global ID and zero margin"):
        validate_scene_result_arrays(v5_scene)
