from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.tasks.person_tracking.review.service import TrackingReviewService
from src.tasks.person_tracking.review.sources import (
    PoseSource,
)
from src.tasks.person_tracking.review.web import create_app
from tests.support.tasks.person_tracking.review import (
    campaign_fixture as campaign_fixture,
)
from tests.support.tasks.person_tracking.review import resolver
from tests.support.tasks.player_detection.pose_images import web_images


def test_pose_dataset_http_separates_raw_boxes_and_approved_joints(
    campaign_fixture: tuple[PoseSource, Path, Path], tmp_path: Path
) -> None:
    _, root, dataset = campaign_fixture
    web_images(tmp_path / "data/ball_detection/web", ("extra",), append=True)
    service = TrackingReviewService(
        resolver=resolver(tmp_path), pose_datasets=(dataset,)
    )
    client = TestClient(create_app(service))
    group = client.get("/api/catalog").json()["groups"][0]
    key = next(r["key"] for r in group["records"] if r["available"])
    endpoint = f"/api/sequences/{key}/frames/1"
    track = client.get(endpoint).json()["tracks"][0]
    assert track["box"] == [2, 2, 15, 20] and track["raw_keypoints"] is None
    assert track["adopted_pose"]["keypoints"][0] == [7, 19, 0.75]
    assert client.get(endpoint + "/image").headers["content-type"] == "image/jpeg"
    (root / "tracks.npz").write_bytes(b"replaced")
    assert client.get(endpoint).status_code == 409
