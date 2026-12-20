from __future__ import annotations

import hashlib

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.tasks.player_detection.review.service import PlayerReviewService, StoreReview
from src.tasks.player_detection.review.web import create_app
from tests.support.tasks.player_detection.review import review as review


def test_review_http_is_readonly_and_has_no_arbitrary_file_or_prediction_access(review: StoreReview) -> None:
    service = PlayerReviewService(review.store.directory.parent.parent)
    with TestClient(create_app(service)) as client:
        params = {"dataset": review.store.directory.name, "clip": review.store.clips[0].clip_id, "frame": 1}
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in review.store.directory.rglob("*") if p.is_file()}
        response = client.get("/api/frame", params=params)
        assert response.status_code == 200
        assert response.json()["source_frame_index"] == int(review.store.frames["source_frame_index"][0])
        jpeg = client.get("/api/image", params=params)
        assert jpeg.headers["content-type"] == "image/jpeg"
        decoded = cv2.imdecode(np.frombuffer(jpeg.content, np.uint8), cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(decoded, review.store.read_bgr(0))
        assert client.get("/api/frame", params={**params, "frame": 0}).status_code == 404
        assert client.get("/api/image", params={**params, "dataset": "../../etc"}).status_code == 404
        assert client.get("/api/clips", params={"dataset": params["dataset"], "flag": "unresolved"}).json()["total"] == 1
        assert client.get("/api/clips", params={"dataset": params["dataset"], "flag": "invented"}).status_code == 422
        assert client.post("/api/infer", json={}).status_code == 405
        assert client.post("/api/frame", json={}).status_code == 405
        assert client.get("/api/catalog", headers={"host": "external.invalid"}).status_code == 400
        assert client.get("/static/not-an-asset.txt").status_code == 404
        after = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in review.store.directory.rglob("*") if p.is_file()}
        assert before == after
