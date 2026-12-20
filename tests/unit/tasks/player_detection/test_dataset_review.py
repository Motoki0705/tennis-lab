"""Review keeps partial, unlocated and unstored states distinct on CPU."""

from __future__ import annotations

from pathlib import Path

from src.tasks.player_detection.review.service import (
    PlayerReviewService,
)
from src.tasks.player_detection.review.web import create_app


def test_review_api_declares_only_read_routes(tmp_path: Path) -> None:
    app = create_app(PlayerReviewService(tmp_path))
    paths = app.openapi()["paths"]
    assert {"/api/frame", "/api/image"} <= paths.keys()
    assert "/api/infer" not in paths
    assert all(set(operations) == {"get"} for operations in paths.values())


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
