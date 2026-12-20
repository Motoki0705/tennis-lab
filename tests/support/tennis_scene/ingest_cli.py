from __future__ import annotations

from pathlib import Path

import pytest

from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match
from src.tennis_scene.analytics.ingest.score_adapter import ScoredVideo, read_scores
from tests.support.tennis_scene.analytics_ingest import (
    IngestFixture,
    make_ingest_fixture,
)


@pytest.fixture
def inputs(tmp_path: Path) -> IngestFixture:
    return make_ingest_fixture(tmp_path)


def _scores(inputs: IngestFixture) -> ScoredVideo:
    return read_scores(
        read_annotated_match(inputs.root, manifest_sha256=inputs.manifest_sha256),
        inputs.match_directory,
        inputs.resolver(),
    )
