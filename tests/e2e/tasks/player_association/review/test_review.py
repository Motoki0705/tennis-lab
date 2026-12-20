from __future__ import annotations

from fastapi.testclient import TestClient

from src.tasks.player_association.review.service import AssociationReviewService
from src.tasks.player_association.review.web import create_app
from tests.unit.tasks.player_association.review.conftest import (
    review_inputs as review_inputs,
)
from tests.unit.tasks.player_association.review.conftest import service as service


def test_http_routes_are_read_only_and_reject_unknown_ids(
    service: AssociationReviewService,
) -> None:
    client = TestClient(create_app(service))
    assert (
        client.get("/").status_code == client.get("/static/app.js").status_code == 200
    )
    assert client.get("/static/secret.txt").status_code == 404
    assert client.get("/api/clip", params={"clip": "../clip"}).status_code == 404
    assert (
        client.get(
            "/api/frame", params={"clip": "match_001/clip_000", "frame": 5}
        ).status_code
        == 422
    )
    assert (
        client.get(
            "/api/image",
            params={"clip": "match_001/clip_000", "camera": "missing", "frame": 0},
        ).status_code
        == 422
    )
    assert client.post("/api/frame").status_code == 405
    response = client.get(
        "/api/frame", params={"clip": "match_001/clip_000", "frame": 1}
    )
    assert response.status_code == 200
    assert any(o["label_state"] == "ambiguous" for o in response.json()["observations"])
