"""Tests for the canonical tennis-scene schema and NPZ archive boundary."""

from __future__ import annotations

import importlib
import json
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import src.tennis_scene as tennis_scene_package
from src.tennis_scene.archive import load_scene_result, save_scene_result
from src.tennis_scene.ball_event_labels import EventSource
from src.tennis_scene.ball_event_schema import BALL_EVENT_FIELDS
from src.tennis_scene.schema import (
    SCENE_MASK_FIELDS,
    SCENE_REASON_FIELDS,
    SceneResult,
)


def test_ball_archive_contract_has_camera_time_streams_but_no_ball_ids(
    tmp_path: Path,
    v2_scene: SceneResult,
) -> None:
    path = tmp_path / "ball-streams.npz"
    assert v2_scene.ball_uv is not None
    expected_uv = v2_scene.ball_uv.copy()

    save_scene_result(v2_scene, path)
    actual = load_scene_result(path)

    assert actual.ball_uv is not None
    assert actual.ball_vis is not None
    assert actual.ball_uv.shape == (2, 3, 2)
    assert actual.ball_vis.shape == (2, 3)
    assert actual.ball_uv.dtype == np.float32
    assert actual.ball_vis.dtype == np.bool_
    np.testing.assert_array_equal(actual.ball_uv, expected_uv)
    assert actual.player_track_ids is not None
    assert not hasattr(actual, "ball_track_ids")
    with np.load(path, allow_pickle=False) as archive:
        assert archive["ball_uv"].shape == (2, 3, 2)
        assert archive["ball_vis"].shape == (2, 3)
        np.testing.assert_array_equal(archive["ball_uv"], expected_uv)
        assert "player_track_ids" in archive.files
        assert "ball_track_ids" not in archive.files


def test_archive_preserves_absent_optional_arrays(tmp_path: Path, v2_scene: SceneResult) -> None:
    assert v2_scene.player_smpl_valid is not None
    expected = replace(
        v2_scene,
        smpl_body_pose=None,
        smpl_global_orient=None,
        smpl_betas=None,
        smpl_vertices_local=None,
        player_smpl_valid=np.zeros_like(v2_scene.player_smpl_valid),
        player_track_ids=None,
    )
    path = tmp_path / "minimal.npz"

    save_scene_result(expected, path)
    actual = load_scene_result(path)

    assert actual.smpl_body_pose is None
    assert actual.smpl_global_orient is None
    assert actual.smpl_betas is None
    assert actual.smpl_vertices_local is None
    assert actual.player_track_ids is None


def test_load_rejects_missing_metadata_sidecar(tmp_path: Path) -> None:
    path = tmp_path / "scene.npz"
    np.savez_compressed(path, ignored=np.array([1]))

    with pytest.raises(FileNotFoundError, match="metadata sidecar"):
        load_scene_result(path)


def test_load_rejects_non_object_metadata(tmp_path: Path, v2_scene: SceneResult) -> None:
    path = tmp_path / "scene.npz"
    save_scene_result(v2_scene, path)
    path.with_suffix(".metadata.json").write_text(
        json.dumps(["not", "an", "object"]), encoding="utf-8"
    )

    with pytest.raises(TypeError, match="must be a JSON object"):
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


def test_v2_round_trip_preserves_arrays_and_explicit_validity(tmp_path: Path, v2_scene: SceneResult) -> None:
    expected = replace(
        v2_scene,
        court_kp=np.linspace(.1, .9, v2_scene.court_kp.size, dtype=np.float32).reshape(v2_scene.court_kp.shape),
        player_yaw=np.array([[0., 0., .5]], np.float32),
        player_track_ids=np.array([4], np.int32),
        ball_3d=np.array([[0., 0., 0.], [0., 0., 0.], [1., 2., 3.]], np.float32),
        ball_3d_valid=np.array([True, False, True]),
        ball_rejection_code=np.array([0, 1, 0], np.uint8),
        gvhmr_aligned_player_position=np.full_like(v2_scene.player_position, 10),
        gvhmr_aligned_player_yaw=np.full_like(v2_scene.player_yaw, .5),
        gvhmr_aligned_smpl_global_orient=np.ones((1, 3, 3), np.float32),
        gvhmr_aligned_smpl_vertices_local=np.full((1, 3, 5, 3), 2, np.float32),
    )
    save_scene_result(expected, tmp_path / "scene.npz")
    actual = load_scene_result(tmp_path / "scene.npz")
    assert actual.schema_version == 2
    for field in fields(SceneResult):
        value, restored = getattr(expected, field.name), getattr(actual, field.name)
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(restored, value)
            assert restored.dtype == value.dtype
        else:
            assert restored == value
    # Identical zero coordinates represent a valid origin at frame 0 and
    # missing geometry at frame 1. Only the stored masks/reasons distinguish them.
    for geometry, mask, reason in (
        ("player_position", "player_valid", "player_rejection_code"),
        ("player_kp_3d", "player_kp_3d_vis", "player_kp_3d_rejection_code"),
        ("ball_3d", "ball_3d_valid", "ball_rejection_code"),
    ):
        coordinates = getattr(actual, geometry)
        valid = getattr(actual, mask)
        codes = getattr(actual, reason)
        if geometry != "ball_3d":
            coordinates, valid, codes = coordinates[0], valid[0], codes[0]
        assert not coordinates[:2].any()
        assert valid[0].all() and not valid[1].any()
        assert (codes[0] == 0).all() and (codes[1] != 0).all()


def test_v2_save_rejects_inconsistent_validity(tmp_path: Path, v2_scene: SceneResult) -> None:
    v2_scene.player_valid = None
    path = tmp_path / "scene.npz"
    with pytest.raises(ValueError, match="player_valid must be boolean"):
        save_scene_result(v2_scene, path)
    assert not path.exists()
    assert not path.with_suffix(".metadata.json").exists()


def _v3(scene: SceneResult, source: EventSource) -> SceneResult:
    provenance: dict[str, Any] = {"code_commit": "a" * 40}
    columns = {}
    if source == "annotation":
        provenance.update(annotation_sha256="b" * 64, labeler="chatgpt", labeler_original="ChatGPT")
        columns = {
            "ball_event_status": np.array([0, 2], np.uint8),
            "ball_event_frame_uncertainty": np.array([3, 255], np.uint8),
            "ball_event_in_point": np.array([True, False]),
            "ball_event_subtype": np.array([0, 5], np.uint8),
            "ball_event_side": np.array([-1, 0], np.int8),
        }
    else:
        provenance.update({"thresholds": {"separation_s": .1}} if source == "rule" else {"checkpoint_sha256": "c" * 64})
        columns["ball_event_score"] = np.array([.7, .2], np.float32)
    return replace(scene,
        metadata={**scene.metadata, "scene_schema_version": 3, "ball_events": {
            "version": 1, "source": source, "classes": ["shot", "bounce", "net"],
            "statuses": ["certain", "probable", "uncertain"],
            "subtypes": ["serve", "groundstroke", "volley", "smash", "let_cord", "net_fault", "other", None],
            "provenance": provenance,
        }},
        ball_event_frame=np.array([0, 2], np.int32),
        ball_event_kind=np.array([0, 2], np.uint8),
        ball_event_coverage=np.array([True, True, False]),
        **columns,
    )


@pytest.mark.parametrize("source", ["annotation", "rule", "refiner"])
def test_v3_roundtrip_preserves_source_columns_and_array_types(
    source: EventSource, tmp_path: Path, v2_scene: SceneResult,
) -> None:
    expected = _v3(v2_scene, source)
    path = tmp_path / "scene.npz"
    save_scene_result(expected, path)
    actual = load_scene_result(path)
    assert actual.schema_version == 3
    assert actual.metadata == expected.metadata
    with np.load(path) as archive:
        assert ("ball_event_score" in archive.files) == (source != "annotation")
        for name in (*SCENE_MASK_FIELDS, *SCENE_REASON_FIELDS, *BALL_EVENT_FIELDS):
            value = getattr(actual, name)
            if getattr(expected, name) is None:
                assert value is None and name not in archive.files
            else:
                assert value.dtype == getattr(expected, name).dtype
                np.testing.assert_array_equal(value, getattr(expected, name))


@pytest.mark.parametrize(("field", "value", "message"), [
    ("ball_event_frame", np.array([-1, 2], np.int32), "outside the scene"),
    ("ball_event_frame", np.array([0, 3], np.int32), "outside the scene"),
    ("ball_event_frame", np.array([2, 0], np.int32), "frame order"),
    ("ball_event_frame", np.array([0, 2], np.int64), "int32"),
    ("ball_event_kind", np.array([0, 7], np.uint8), "kind"),
    ("ball_event_status", np.array([0, 3], np.uint8), "status"),
    ("ball_event_subtype", np.array([0, 9], np.uint8), "subtype"),
    ("ball_event_side", np.array([2, 0], np.int8), "side"),
    ("ball_event_in_point", np.array([0, 1], np.uint8), "bool"),
    ("ball_event_status", np.array([0], np.uint8), "length 2"),
    ("ball_event_coverage", np.array([True, False]), "length 3"),
    ("ball_event_score", np.empty(0, np.float32), "columns disagree"),
    ("ball_event_frame_uncertainty", None, "columns disagree"),
])
def test_v3_save_and_load_reject_invalid_event_columns(
    field: str, value: Any, message: str, tmp_path: Path, v2_scene: SceneResult,
) -> None:
    path = tmp_path / "scene.npz"
    scene = _v3(v2_scene, "annotation")
    save_scene_result(scene, path)
    with pytest.raises(ValueError, match=message):
        save_scene_result(replace(scene, **{field: value}), path)
    with np.load(path) as archive:
        arrays = dict(archive)
    if value is None:
        del arrays[field]
    else:
        arrays[field] = value
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match=message):
        load_scene_result(path)


def test_v3_rejects_duplicate_kind_and_frame_but_allows_two_kinds_at_one_frame(
    tmp_path: Path, v2_scene: SceneResult,
) -> None:
    path = tmp_path / "scene.npz"
    scene = replace(_v3(v2_scene, "annotation"), ball_event_frame=np.array([1, 1], np.int32))
    save_scene_result(scene, path)
    bad: np.ndarray = np.zeros(2, dtype=np.uint8)
    with pytest.raises(ValueError, match="Duplicate"):
        save_scene_result(replace(scene, ball_event_kind=bad), path)
    with np.load(path) as archive:
        arrays = {**archive, "ball_event_kind": bad}
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="Duplicate"):
        load_scene_result(path)


def test_v2_archive_cannot_carry_event_columns(tmp_path: Path, v2_scene: SceneResult) -> None:
    path = tmp_path / "scene.npz"
    field = np.array([0], np.int32)
    with pytest.raises(ValueError, match="require SceneResult v3"):
        save_scene_result(replace(v2_scene, ball_event_frame=field), path)
    save_scene_result(v2_scene, path)
    with np.load(path) as archive:
        arrays = {**archive, "ball_event_frame": field}
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="require SceneResult v3"):
        load_scene_result(path)


def test_v3_preserves_original_validity_contract(tmp_path: Path, v2_scene: SceneResult) -> None:
    path = tmp_path / "scene.npz"
    scene = _v3(v2_scene, "rule")
    save_scene_result(scene, path)
    with np.load(path) as archive:
        arrays = {**archive, "ball_3d_valid": archive["ball_3d_valid"].astype(np.uint8)}
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="ball_3d_valid"):
        load_scene_result(path)


def test_v2_load_rejects_archive_without_a_mask(tmp_path: Path, v2_scene: SceneResult) -> None:
    path = tmp_path / "scene.npz"
    save_scene_result(v2_scene, path)
    with np.load(path) as archive:
        arrays = {name: archive[name] for name in archive.files if name != "ball_3d_valid"}
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="v2 archive requires ball_3d_valid"):
        load_scene_result(path)


@pytest.mark.parametrize("version", [None, 1], ids=["missing", "unsupported"])
def test_archive_requires_supported_scene_version(
    tmp_path: Path, v2_scene: SceneResult, version: int | None,
) -> None:
    path = tmp_path / "scene.npz"
    save_scene_result(v2_scene, path)
    if version is None:
        del v2_scene.metadata["scene_schema_version"]
    else:
        v2_scene.metadata["scene_schema_version"] = version
    path.with_suffix(".metadata.json").write_text(json.dumps(v2_scene.metadata))

    with pytest.raises(ValueError, match=r"metadata\.scene_schema_version"):
        load_scene_result(path)
    output = tmp_path / "invalid.npz"
    with pytest.raises(ValueError, match=r"metadata\.scene_schema_version"):
        save_scene_result(v2_scene, output)
    assert not output.exists()
    assert not output.with_suffix(".metadata.json").exists()


def test_v4_roundtrip_preserves_detailed_subtypes_and_omits_in_point(
    tmp_path: Path, v4_scene: SceneResult,
) -> None:
    expected = v4_scene
    path = tmp_path / "scene_v4.npz"
    save_scene_result(expected, path)
    actual = load_scene_result(path)
    assert actual.schema_version == 4
    assert actual.metadata == expected.metadata
    assert actual.metadata["ball_events"]["version"] == 2
    assert actual.ball_event_in_point is None
    assert actual.ball_event_score is None
    with np.load(path) as archive:
        assert "ball_event_in_point" not in archive.files
        assert "ball_event_score" not in archive.files
        for name in (*SCENE_MASK_FIELDS, *SCENE_REASON_FIELDS, *BALL_EVENT_FIELDS):
            value = getattr(actual, name)
            if getattr(expected, name) is None:
                assert value is None and name not in archive.files
            else:
                assert value.dtype == getattr(expected, name).dtype
                np.testing.assert_array_equal(value, getattr(expected, name))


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
