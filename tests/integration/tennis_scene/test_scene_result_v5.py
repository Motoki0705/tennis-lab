from __future__ import annotations

from pathlib import Path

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
