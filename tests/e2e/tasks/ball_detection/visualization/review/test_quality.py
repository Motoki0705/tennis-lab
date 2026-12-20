from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.tasks.base.visualization.detection.web import create_detection_app
from tests.support.tasks.ball_detection.quality import quality_service


def test_http_exposes_explicit_review_state_without_gpu_or_checkpoint(tmp_path: Path) -> None:
    service = quality_service(tmp_path)
    client = TestClient(create_detection_app(service, task="ball_detection", mode="review", service_config={}))
    scenes = client.get("/api/scenes", params={"dataset": "web", "source": "web", "review_state": "unreviewed"})
    assert scenes.status_code == 200
    scene = scenes.json()["items"][0]["id"]
    response = client.get("/api/review", params={"scene": scene})
    assert response.status_code == 200
    assert response.json()["positions"]["unreviewed"] == [6]
    assert client.get("/api/scenes", params={"dataset": "web", "split": "invalid"}).status_code == 422
    assert client.get("/static/review.mjs").status_code == 200
