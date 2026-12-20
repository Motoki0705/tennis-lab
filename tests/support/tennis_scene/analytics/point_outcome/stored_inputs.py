from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.tennis_scene.analytics.ingest.score_adapter import ScoredVideo
from src.tennis_scene.analytics.point_outcome.ground_truth import (
    GroundTruth,
)
from tests.support.tennis_scene.analytics_ingest import digest, write_json
from tests.support.tennis_scene.analytics_outcome_gt import load_ground_truth


@pytest.fixture
def reference(
    tmp_path: Path, gt_inputs: tuple[ScoredVideo, dict[str, Any]]
) -> tuple[ScoredVideo, GroundTruth]:
    video, data = gt_inputs
    file = tmp_path / "synthetic-labels.json"
    write_json(file, data)
    return video, load_ground_truth(file, video, expected_sha256=digest(file))
