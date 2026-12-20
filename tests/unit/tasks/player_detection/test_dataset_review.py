"""Review keeps partial, unlocated and unstored states distinct on CPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.tasks.player_detection.review.service import (
    PlayerReviewService,
    missing_ranges,
)
from src.tasks.player_detection.review.web import create_app


def test_sparse_store_reports_inclusive_gaps_at_both_ends() -> None:
    assert missing_ranges(np.array([1, 2, 5]), 7) == [[0, 0], [3, 4], [6, 6]]


def test_review_api_declares_only_read_routes(tmp_path: Path) -> None:
    app = create_app(PlayerReviewService(tmp_path))
    paths = app.openapi()["paths"]
    assert {"/api/frame", "/api/image"} <= paths.keys()
    assert "/api/infer" not in paths
    assert all(set(operations) == {"get"} for operations in paths.values())


def test_catalogue_reports_missing_or_invalid_stores_without_substitute_data(tmp_path: Path) -> None:
    empty = PlayerReviewService(tmp_path)
    assert empty.catalog()["datasets"] == []
    invalid = tmp_path / "player_detection/broken"
    invalid.mkdir(parents=True)
    (invalid / "metadata.json").write_text('{"schema_version":"unknown"}')
    service = PlayerReviewService(tmp_path)
    assert service.catalog()["datasets"][0]["available"] is False
    assert "Unsupported player store schema" in service.catalog()["datasets"][0]["reason"]
    with pytest.raises(FileNotFoundError, match="unavailable"):
        service.review("broken")


def test_catalogue_rejects_version_symlink_outside_data_root(tmp_path: Path) -> None:
    data_root = tmp_path / "elsewhere"
    base = data_root / "player_detection"
    base.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "metadata.json").write_text("{}")
    (base / "escaped").symlink_to(outside, target_is_directory=True)
    service = PlayerReviewService(data_root)
    assert service.catalog()["datasets"][0]["available"] is False
    assert "escapes" in service.catalog()["datasets"][0]["reason"]
