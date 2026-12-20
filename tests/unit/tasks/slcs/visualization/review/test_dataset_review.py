"""SLCS review preserves canonical pseudo labels and rejects stale artifacts."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.tasks.slcs.visualization.review.dataset_service import SLCSDatasetReviewService
from tests.support.tasks.slcs.review import dataset as dataset
from tests.support.tasks.slcs.review import published_scene
from tests.support.tasks.slcs.review import source_dataset as source_dataset


def test_symlink_escape_is_rejected(dataset: Path, tmp_path: Path) -> None:
    archive = published_scene(dataset)
    outside = tmp_path / "outside.npz"
    archive.rename(outside)
    archive.symlink_to(outside)
    service = SLCSDatasetReviewService(dataset)
    with pytest.raises(ValueError, match="escapes"):
        service.scene("match_001", "clip_000")
