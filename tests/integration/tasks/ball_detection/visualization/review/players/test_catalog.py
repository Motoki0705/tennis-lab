from __future__ import annotations

from typing import Any

import pytest

from tests.support.tasks.ball_detection.player_catalog import assets as assets
from tests.support.tasks.ball_detection.visualization.review.players.catalog_fixtures import (
    preview,
)
from tests.support.tasks.player_detection.pose_images import web_images


def test_appended_store_join_mask_raw_ids_and_gap_breaks(
    assets: dict[str, Any],
) -> None:
    assets["public"] = web_images(assets["snapshot"], ("extra",), count=6, append=True)
    result = preview(assets)
    assert result["available"] and result["status"] == "approved"
    people = result["items"]
    assert people[0]["people"][0]["id"] == "player_1"
    assert people[0]["people"][0]["raw_track_id"] == 7
    assert people[0]["people"][0]["keypoints"][0][2] == pytest.approx(
        1.7
    )  # never clamp scores
    assert people[2]["people"] == []
    assert len(people[3]["people"][0]["trail"]) == 1  # missing frame 2
    assert len(people[5]["people"][0]["trail"]) == 2  # segment break at 4
    raw = preview(assets, mode="raw")
    assert [p["id"] for p in raw["items"][0]["people"]] == ["raw_7", "raw_19"]
    assert [p["id"] for p in raw["items"][2]["people"]] == ["raw_19"]
    assert raw["raw_kind"] == "keypoints"
    assert raw["items"][0]["people"][0]["keypoints"][0][2] == pytest.approx(1.7)


def test_replaced_artifact_is_not_served_from_cache(assets: dict[str, Any]) -> None:
    preview(assets)
    (assets["poses"] / "clips/a.npz").write_bytes(b"replaced")
    with pytest.raises(ValueError, match="checksum"):
        preview(assets)
