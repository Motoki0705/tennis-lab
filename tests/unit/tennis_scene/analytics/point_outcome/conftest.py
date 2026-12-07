"""Terminal reference rows for the synthetic match."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match
from src.tennis_scene.analytics.ingest.score_adapter import ScoredVideo, read_scores
from tests.support.tennis_scene.analytics_ingest import make_ingest_fixture
from tests.support.tennis_scene.analytics_outcome_gt import outcome_gt_document


@pytest.fixture
def gt_inputs(tmp_path: Path) -> tuple[ScoredVideo, dict[str, Any]]:
    fixture = make_ingest_fixture(tmp_path, native=True)
    release = read_annotated_match(fixture.root, manifest_sha256=fixture.manifest_sha256)
    video = read_scores(release, fixture.match_directory, fixture.resolver())
    return video, outcome_gt_document(video)
