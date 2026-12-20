from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest

from src.tennis_scene.archive import load_scene_result, save_scene_result
from src.tennis_scene.ball_event_labels import EventSource
from src.tennis_scene.ball_event_schema import BALL_EVENT_FIELDS
from src.tennis_scene.schema import (
    SCENE_MASK_FIELDS,
    SCENE_REASON_FIELDS,
    SceneResult,
)
from tests.support.tennis_scene.archive_fixtures import _v3
from tests.unit.tennis_scene.conftest import v2_scene as v2_scene
from tests.unit.tennis_scene.conftest import v4_scene as v4_scene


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
