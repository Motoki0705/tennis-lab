from pathlib import Path

import pytest

from src.tennis_scene.evaluation.match import (
    read_match_splits,
    read_player_identity_reference,
)
from src.tennis_scene.match_layout import MatchLayout
from src.utils.io import save_json_atomic
from tests.support.tennis_scene.video_dataset import write_clip_metadata


@pytest.fixture
def layout(tmp_path: Path) -> MatchLayout:
    layout = MatchLayout(tmp_path / "match_007")
    for name in ("clip_003", "clip_015"):
        write_clip_metadata(layout.root, layout.clip_id(name))
    return layout


def test_split_assignments_require_exact_inventory(layout: MatchLayout) -> None:
    partitions = {"train": ["clip_015"], "val": [], "test": ["clip_003"]}
    document = {"schema_version": 1, "match_id": layout.match_id, "splits": partitions}
    save_json_atomic(document, layout.evaluation_splits_json)
    splits, digest = read_match_splits(layout)
    assert splits.assignments() == {"clip_015": "train", "clip_003": "test"}
    assert len(digest) == 64
    partitions["val"] = ["clip_015"]
    save_json_atomic(document, layout.evaluation_splits_json)
    with pytest.raises(ValueError, match="unique clip names"):
        read_match_splits(layout)
    partitions["val"] = []
    partitions["test"] = ["clip_014"]
    save_json_atomic(document, layout.evaluation_splits_json)
    with pytest.raises(ValueError, match="clip inventory"):
        read_match_splits(layout)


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
