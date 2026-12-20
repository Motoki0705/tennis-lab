from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from fastapi.testclient import TestClient

from src.tasks.ball_detection.visualization.inference.service import (
    DetectionService,
)
from src.tasks.base.visualization.detection.web import create_detection_app
from tests.support.tasks.ball_detection.inference import build_service
from tests.unit.tasks.ball_detection.visualization.conftest import (
    make_clip_dataset as make_clip_dataset,
)
from tests.unit.tasks.ball_detection.visualization.conftest import (
    make_tiny_checkpoint as make_tiny_checkpoint,
)


def _client(
    service: DetectionService, *, mode: str
) -> TestClient:
    return TestClient(
        create_detection_app(
            service,
            task="ball_detection",
            mode=mode,  # type: ignore[arg-type]
            service_config={"project_root": str(service.project_root)},
        )
    )


def test_shared_app_serves_catalog_preview_image_and_cpu_inference(
    tmp_path: Path,
    make_clip_dataset: Callable[..., Path],
    make_tiny_checkpoint: Callable[..., Path],
) -> None:
    service = build_service(
        tmp_path,
        make_clip_dataset=make_clip_dataset,
        make_tiny_checkpoint=make_tiny_checkpoint,
    )
    client = _client(service, mode="inference")
    catalog = client.get("/api/catalog").json()
    assert catalog["task"] == "ball_detection"
    assert catalog["mode"] == "inference"

    scenes = client.get("/api/scenes", params={"dataset": "web"}).json()
    assert scenes["total"] == 2
    scene = scenes["items"][0]["id"]
    preview = client.get("/api/preview", params={"scene": scene, "count": 2}).json()
    assert preview["items"][0]["gt"]["points"][0]["x"] == 10.0
    image = client.get("/api/image", params={"scene": scene, "frame": 0})
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/jpeg"
    assert image.content[:2] == b"\xff\xd8"

    response = client.post(
        "/api/infer",
        json={
            "checkpoint": "run-local.ckpt",
            "scene": scene,
            "start": 0,
            "count": 2,
            "threshold": 0.5,
            "device": "cpu",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["metrics"]["window"]["count"] == 2
    assert len(payload["items"]) == 2


def test_shared_app_rejects_invalid_request_before_inference(
    tmp_path: Path,
    make_clip_dataset: Callable[..., Path],
    make_tiny_checkpoint: Callable[..., Path],
) -> None:
    service = build_service(
        tmp_path,
        make_clip_dataset=make_clip_dataset,
        make_tiny_checkpoint=make_tiny_checkpoint,
    )
    client = _client(service, mode="inference")
    response = client.post(
        "/api/infer",
        json={
            "checkpoint": "run-local.ckpt",
            "scene": "web::chat_annotation/game1__Clip1",
            "start": 0,
            "count": 3,
            "device": "cpu",
        },
    )
    assert response.status_code == 422
    assert "temporal window" in response.json()["detail"]

    review_client = _client(service, mode="review")
    assert (
        review_client.post(
            "/api/infer",
            json={"checkpoint": "run-local.ckpt", "scene": "web::chat_annotation/game1__Clip1"},
        ).status_code
        == 403
    )
