import pytest

from src.tennis_scene.evaluation.match import (
    read_match_splits,
)
from src.tennis_scene.match_layout import MatchLayout
from src.utils.io import save_json_atomic
from tests.support.tennis_scene.evaluation.match_fixtures import layout as layout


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
