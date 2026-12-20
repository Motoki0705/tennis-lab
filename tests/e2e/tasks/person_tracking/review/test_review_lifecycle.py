from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.tasks.person_tracking.review.service import TrackingReviewService
from src.tasks.person_tracking.review.web import create_app
from tests.support.tasks.person_tracking.review import (
    campaign_fixture as campaign_fixture,
)
from tests.support.tasks.person_tracking.review_cases.review_fixtures import (
    sample,
)


def test_http_is_read_only_and_never_exposes_a_missing_box() -> None:
    sequence = sample()
    service = SimpleNamespace(
        load=lambda key: (
            sequence if key == "sample" else (_ for _ in ()).throw(KeyError(key))
        ),
        catalog=lambda: {"read_only": True},
    )
    with TestClient(create_app(cast(TrackingReviewService, service))) as client:
        assert client.get("/api/catalog").json()["read_only"] is True
        assert (
            client.get("/api/sequences/sample/frames/2").json()["tracks"][0]["box"]
            is None
        )
        image = client.get("/api/sequences/sample/frames/2/image")
        decoded = cv2.imdecode(np.frombuffer(image.content, np.uint8), cv2.IMREAD_COLOR)
        assert image.status_code == 200 and decoded is not None
        assert decoded.shape == (48, 64, 3)
        assert client.get("/api/sequences/sample/frames/4/image").status_code == 404
        assert client.get("/api/sequences/unknown").status_code == 404
        assert client.post("/api/sequences/sample").status_code == 405
        assert client.get("/static/%2e%2e/sources.py").status_code == 404
