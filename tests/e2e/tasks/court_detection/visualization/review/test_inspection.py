from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.tasks.base.visualization.detection.web import create_detection_app
from src.tasks.court_detection.visualization.inference.service import DetectionService
from tests.unit.tasks.court_detection.visualization.conftest import (
    review_project as review_project,
)


def test_dataset_map_and_read_only_routes(review_project: Path) -> None:
    service = DetectionService(project_root=review_project)
    client = TestClient(
        create_detection_app(
            service, task="court_detection", mode="review", service_config={}
        )
    )
    catalog = client.get("/api/catalog").json()
    assert len(catalog["court_review"]["families"]) == 2
    synthetic = catalog["court_review"]["families"][1]
    assert synthetic["splits"]["val"]["count"] == 1
    assert synthetic["stored_count"] == 3
    assert synthetic["schema"] == "canonical_court_dataset_v3"
    scene = service.scenes("tennis_court_detector/train")["items"][0]["id"]
    assert (
        client.get("/api/court/annotation", params={"scene": scene}).status_code == 200
    )
    assert (
        client.get(
            "/api/court/annotation", params={"scene": "../etc/passwd"}
        ).status_code
        == 422
    )
    assert (
        client.get(
            "/api/court/annotation",
            params={"scene": "tennis_court_detector/train::../etc"},
        ).status_code
        == 404
    )
    assert (
        client.post("/api/court/annotation", params={"scene": scene}).status_code == 405
    )
    assert client.get("/task-static/review.mjs").status_code == 200
    assert client.get("/task-static/review.css").status_code == 200
    assert client.get("/task-static/inspection.py").status_code == 404
    assert client.get("/task-static/%2e%2e%2finspection.py").status_code == 404
    assert (
        client.get(
            "/api/scenes",
            params={
                "dataset": "tennis_court_detector/train",
                "sample_state": "out_of_frame",
                "source": "tracknet",
            },
        ).status_code
        == 422
    )
    assert (
        client.get(
            "/api/scenes",
            params={
                "dataset": "tennis_court_detector/train",
                "sample_state": "occluded",
            },
        ).status_code
        == 422
    )
