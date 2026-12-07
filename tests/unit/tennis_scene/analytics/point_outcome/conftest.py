"""Frozen terminal GT rows for the synthetic V4 ingest fixture."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.tennis_scene.analytics.ingest.score_adapter import ScoredVideo, read_scores
from src.tennis_scene.analytics.ingest.v4_reader import read_v4
from tests.support.tennis_scene.analytics_ingest import make_ingest_fixture
from tests.support.tennis_scene.analytics_outcome_gt import outcome_gt_document


@pytest.fixture
def gt_inputs(tmp_path: Path) -> tuple[ScoredVideo, dict[str, Any]]:
    fixture = make_ingest_fixture(tmp_path)
    release = read_v4(
        fixture.root,
        manifest_sha256=fixture.manifest_sha256,
        verify_scene_exports=False,
    )
    video = read_scores(release, fixture.match_directory, fixture.resolver())
    return video, outcome_gt_document(video)
