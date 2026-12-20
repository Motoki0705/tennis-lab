from __future__ import annotations

from typing import Any

from src.tasks.ball_detection.visualization.inference.service import DetectionService
from tests.support.tasks.ball_detection.player_catalog import assets as assets
from tests.support.tasks.player_detection.pose_images import web_images


def test_status_filter_and_raw_api_use_stable_clip_id(assets: dict[str, Any]) -> None:
    from fastapi.testclient import TestClient

    from src.tasks.base.visualization.detection.web import create_detection_app

    web_images(assets["snapshot"], ("extra",), count=6, append=True)
    service = DetectionService(assets["root"])
    client = TestClient(
        create_detection_app(
            service, task="ball_detection", mode="review", service_config={}
        )
    )
    catalog = client.get("/api/catalog")
    assert catalog.status_code == 200
    assert [
        (item["id"], item["ball_dataset"])
        for item in catalog.json()["player_datasets"]
        if item["available"]
    ] == [(assets["identity"], "web")]
    result = client.get(
        "/api/scenes",
        params={
            "dataset": "web",
            "player_dataset": assets["identity"],
            "player_status": "needs_review",
        },
    )
    assert result.status_code == 200
    assert [i["id"] for i in result.json()["items"]] == [
        "web::chat_annotation/video__held"
    ]
    for clip, mode, expected_id in (
        ("held", "raw", "raw_7"),
        ("approved", "reviewed", "player_1"),
    ):
        result = client.get(
            "/api/players",
            params={
                "scene": f"web::chat_annotation/video__{clip}",
                "dataset": assets["identity"],
                "mode": mode,
                "count": 6,
            },
        )
        assert result.status_code == 200
        items = result.json()["items"]
        assert len(items) == 6
        assert items[0]["people"][0]["id"] == expected_id
        assert all(person["id"] != expected_id for person in items[2]["people"])
    assert (
        client.get(
            "/api/players",
            params={
                "scene": "web::chat_annotation/video__held",
                "dataset": "../../escape",
            },
        ).status_code
        == 422
    )
