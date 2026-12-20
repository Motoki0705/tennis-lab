from pathlib import Path

import pytest

from src.synthetic_data_generation.pipeline import StageName
from src.synthetic_data_generation.pipeline.contracts import (
    StageStatus,
)
from src.synthetic_data_generation.pipeline.run_manifest import MutableRunManifest
from tests.support.synthetic_data_generation.pipeline.run_manifest_fixtures import (
    _request,
)


def test_completed_stage_can_begin_only_after_invalidation(tmp_path: Path) -> None:
    manifest = MutableRunManifest.create(_request(tmp_path))
    manifest.begin(StageName.INGEST)
    manifest.complete(StageName.INGEST, {"frames": 10})

    with pytest.raises(
        ValueError, match="completed stages require explicit invalidation"
    ):
        manifest.begin(StageName.INGEST)

    manifest.invalidate(StageName.INGEST)
    manifest.begin(StageName.INGEST)
    assert manifest.stages[StageName.INGEST].status is StageStatus.RUNNING
    assert manifest.stages[StageName.INGEST].attempt == 2
