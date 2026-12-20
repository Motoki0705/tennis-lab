from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.tasks.slcs.data.annotation import slcs_annotation_dir
from src.tasks.slcs.visualization.review.dataset_service import SLCSDatasetReviewService
from src.tasks.slcs.visualization.review.dataset_web import create_dataset_app
from tests.support.tasks.slcs.review import clip_dir, published_scene
from tests.support.tasks.slcs.review import dataset as dataset
from tests.support.tasks.slcs.review import source_dataset as source_dataset


def test_api_assets_and_read_only_errors(dataset: Path) -> None:
    client = TestClient(create_dataset_app(SLCSDatasetReviewService(dataset)))
    params = {"form": "match_001", "scene": "clip_000"}
    assert client.get("/api/catalog").status_code == 200
    document = client.get("/api/scene", params=params)
    assert document.status_code == 200
    response = client.get(
        "/api/scene/buffer", params={**params, "revision": document.json()["revision"]}
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/octet-stream"
    assert response.headers["x-task"] == "slcs"
    for asset in ("/", "/static/model.mjs", "/static/app.js", "/shared/scene3d.mjs"):
        assert client.get(asset).status_code == 200
    assert client.get("/static/dataset_service.py").status_code == 404
    assert client.post("/api/scene", params=params).status_code == 405
    assert (
        client.get("/api/scene", params={**params, "scene": "../escape"}).status_code
        == 422
    )
    assert client.get("/api/scenes", params={"form": "unknown"}).status_code == 422
    assert (
        client.get(
            "/api/scene/buffer", params={**params, "revision": "stale"}
        ).status_code
        == 409
    )


@pytest.mark.parametrize(
    ("name", "status"),
    # No marker: nothing is published (404). A file the scene index records
    # is missing: the publication is broken (422 from the checksum check).
    [("annotation.json", 404), ("scene.npz", 422), ("scene.metadata.json", 422)],
)
def test_missing_annotation_artifacts_are_not_silently_accepted(
    dataset: Path, name: str, status: int
) -> None:
    folder = slcs_annotation_dir(clip_dir(dataset)) if name == "annotation.json" else published_scene(dataset).parent
    folder.joinpath(name).unlink()
    client = TestClient(create_dataset_app(SLCSDatasetReviewService(dataset)))
    assert (
        client.get(
            "/api/scene", params={"form": "match_001", "scene": "clip_000"}
        ).status_code
        == status
    )
