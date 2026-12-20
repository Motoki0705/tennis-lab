from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.tasks.court_side.review.store import StoreCase
from tests.unit.tasks.court_side.review.conftest import stored_case as stored_case
from tests.unit.tasks.court_side.review.conftest import write_artifact


def test_missing_decision_does_not_become_zero_cost(stored_case: Path) -> None:
    case = StoreCase(stored_case)
    assert case.decision is None
    assert not case.summary()["frame_scores_saved"]
    assert case.summary()["point_sources"]["cam0"]["schema"] == "ball_detections v1"


def test_unsupported_current_points_do_not_fall_back_to_detector(
    stored_case: Path,
) -> None:
    index = stored_case / "scene.json"
    document = json.loads(index.read_text())
    document["artifacts"]["ball_points/cam0"] = write_artifact(
        stored_case, "ball_points/cam0", "ball_points", 99, {}
    )
    index.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="Unsupported ball_points"):
        StoreCase(stored_case)
