from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.synthetic_data_generation.dataset.court.review.service import (
    ReviewService,
)
from src.synthetic_data_generation.dataset.court.review.web import create_app
from tests.support.court_review import owner as owner


def test_api_reports_stale_revision_and_unknown_sample(
    owner: tuple[ReviewService, dict[str, Any], str],
) -> None:
    service, _, revision = owner
    with TestClient(create_app(service)) as client:
        assert client.get("/").status_code == 200
        assert client.get("/static/unknown.js").status_code == 404
        assert (
            client.get("/api/scenes/B00", params={"revision": "old"}).status_code == 409
        )
        assert (
            client.get(
                "/api/scenes/B00/images/missing", params={"revision": revision}
            ).status_code
            == 404
        )
        assert (
            client.get(
                "/api/scenes/B00/images/sample-1",
                params={"revision": revision, "width": -1},
            ).status_code
            == 422
        )
        response = client.get(
            "/api/scenes/B00/images/sample-1",
            params={"revision": revision, "width": 40},
        )
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"
        assert client.post("/api/scenes").status_code == 405
        assert (
            client.get(
                "/api/scenes/B00/images/sample-1",
                params={"revision": revision, "mode": "unknown"},
            ).status_code
            == 422
        )
        raw = client.get(
            "/api/scenes/B00/images/sample-1",
            params={"revision": revision, "mode": "raw", "width": 40},
        )
        assert raw.status_code == 200
        decoded = cv2.imdecode(
            np.frombuffer(raw.content, dtype=np.uint8), cv2.IMREAD_COLOR
        )
        assert decoded is not None
        assert decoded.shape == (20, 40, 3)
        detail = client.get(
            "/api/scenes/B00/samples/sample-1", params={"revision": revision}
        )
        assert detail.status_code == 200
        assert detail.json()["target_court"] is None
        assert detail.json()["camera_to_scene"] == np.eye(4).ravel().tolist()
        assert (
            client.get(
                "/api/scenes/B00/images/sample-1",
                params={"revision": revision, "label_scope": "target"},
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/scenes/B00/images/sample-1",
                params={"revision": revision, "label_scope": "invalid"},
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/scenes/B00/samples/missing", params={"revision": revision}
            ).status_code
            == 404
        )
        assert (
            client.get(
                "/api/scenes/B00/samples/sample-1", params={"revision": "stale"}
            ).status_code
            == 409
        )


def test_rejected_candidate_never_serves_an_accepted_image(
    owner: tuple[ReviewService, dict[str, Any], str],
) -> None:
    service, _, revision = owner
    with TestClient(create_app(service)) as client:
        rejected = client.get(
            "/api/scenes/B00/rejections/reject-1", params={"revision": revision}
        )
        assert rejected.status_code == 200
        assert rejected.json()["visibility"]["projection_recorded"] is False
        assert rejected.json()["image_state"] == "not_retained"
        assert rejected.json()["visibility"]["counts"] is None
        assert (
            client.get(
                "/api/scenes/B00/images/reject-1", params={"revision": revision}
            ).status_code
            == 404
        )
        assert (
            client.get(
                "/api/scenes/B00/rejections/sample-1", params={"revision": revision}
            ).status_code
            == 404
        )
