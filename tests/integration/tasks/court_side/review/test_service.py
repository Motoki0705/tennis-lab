from __future__ import annotations

from pathlib import Path

from src.tasks.court_side.review.service import ReviewService
from tests.support.tennis_scene.match_store import move_into_match
from tests.unit.tasks.court_side.review.conftest import stored_case as stored_case


def test_unresolved_and_interpolated_not_claimed_as_observed(stored_case: Path) -> None:
    service = ReviewService(stored_case)
    unresolved = service.frame(0, 0)["cameras"][0]["point"]
    assert unresolved["uv_px"] is None and not unresolved["observed"]
    interpolated = service.frame(0, 3)["cameras"][0]["point"]
    assert interpolated["uv_px"] == [30, 30] and not interpolated["observed"]
    assert interpolated["kind"] == "interpolated"
    assert service.frame(0, 2)["evidence"]["state"] == "not_saved"


def test_published_match_store_shows_its_own_images(stored_case: Path, tmp_path: Path) -> None:
    service = ReviewService(move_into_match(stored_case, tmp_path / "match_001"))
    assert service.image(0, "cam1", 2).startswith(b"\xff\xd8")
