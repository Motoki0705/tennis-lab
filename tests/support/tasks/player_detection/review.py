from __future__ import annotations

from pathlib import Path

import pytest

from src.tasks.player_detection.data.migration import migrate_v1_store
from src.tasks.player_detection.generate_dataset.builder import build_dataset
from src.tasks.player_detection.review.service import PlayerReviewService, StoreReview
from tests.support.tasks.player_detection.chat_root import make_synthetic_root
from tests.support.tasks.player_detection.store import legacy_store


@pytest.fixture
def review(tmp_path: Path) -> StoreReview:
    synthetic_root = make_synthetic_root(tmp_path)
    directory = build_dataset(synthetic_root.config)
    legacy = legacy_store(directory, directory.parent / "legacy-v1")
    directory = migrate_v1_store(legacy, directory.parent / "migrated-v2")
    service = PlayerReviewService(directory.parent.parent)
    return service.review(directory.name)
