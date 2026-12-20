
import pytest

from src.tennis_scene.evaluation.match import (
    read_player_identity_reference,
)
from src.tennis_scene.match_layout import MatchLayout
from src.utils.io import save_json_atomic
from tests.support.tennis_scene.evaluation.match_fixtures import layout as layout


def test_identity_reference_validates_source_and_mixed_frame_ranges(
    layout: MatchLayout,
) -> None:
    intervals = [
        {"start_frame": 0, "end_frame": 8, "global_player_id": "player_01"},
        {"start_frame": 8, "end_frame": 24, "global_player_id": "player_02"},
    ]
    clip = {
        "num_frames": 24,
        "tracking_sha256": "a" * 64,
        "tracking_artifact_id": "b" * 64,
        "per_player": [
            {
                "local_player_index": 0,
                "player_track_id": 53,
                "status": "mixed_track",
                "global_player_id": None,
                "purity": "mixed",
                "reason": "reviewed switch",
                "frame_intervals": intervals,
            }
        ],
    }
    document = {
        "schema_version": 1,
        "match_id": layout.match_id,
        "source": "annotation",
        "method": "four-view visual review",
        "registry_ids": ["player_01", "player_02"],
        "source_annotation_sha256": "c" * 64,
        "visual_review_sha256": "d" * 64,
        "clips": {"clip_003": clip, "clip_015": clip},
    }
    save_json_atomic(document, layout.evaluation_player_identity_json)
    row = read_player_identity_reference(layout).clips["clip_003"].per_player[0]
    assert row["player_track_id"] == 53
    assert row["frame_intervals"][1] == {
        "start_frame": 8,
        "end_frame": 24,
        "global_player_id": "player_02",
    }
    intervals[1]["end_frame"] = 25
    save_json_atomic(document, layout.evaluation_player_identity_json)
    with pytest.raises(ValueError, match="invalid interval"):
        read_player_identity_reference(layout)
    intervals[1]["end_frame"] = 24
    document["source"] = "auto_link"
    save_json_atomic(document, layout.evaluation_player_identity_json)
    with pytest.raises(ValueError, match="annotation"):
        read_player_identity_reference(layout)
