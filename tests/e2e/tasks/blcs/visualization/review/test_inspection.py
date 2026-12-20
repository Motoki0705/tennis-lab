from __future__ import annotations

import json
import tomllib
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.tasks.blcs.visualization.review import (
    BLCSDatasetReviewService,
    create_dataset_app,
)
from tests.support.tasks.blcs_inspection import _scene
from tests.support.tasks.blcs_inspection import review_root as review_root


def _client(root: Path) -> TestClient:
    return TestClient(create_dataset_app(BLCSDatasetReviewService(root)))


@pytest.mark.parametrize(
    "name,value",
    [
        ("cam_0_ball_vis", np.ones(4, dtype=np.float32)),
        ("cam_0_court_kp_uv", np.zeros((14, 2), dtype=np.float32)),
    ],
)
def test_invalid_array_contract_is_an_explicit_error(
    review_root: Path, name: str, value: np.ndarray
) -> None:
    np.save(_scene(review_root) / f"{name}.npy", value)
    client = _client(review_root)
    params = {"form": "single_object", "scene": "scene_000000"}
    document = client.get("/api/scene", params=params).json()
    response = client.get(
        "/api/inspection", params={**params, "revision": document["revision"]}
    )
    assert response.status_code == 422
    assert f"{name}.npy" in response.text


def test_inspection_requires_the_same_revision_as_the_3d_view(
    review_root: Path,
) -> None:
    client = _client(review_root)
    params = {"form": "single_object", "scene": "scene_000000"}
    revision = client.get("/api/scene", params=params).json()["revision"]
    np.save(
        _scene(review_root) / "cam_0_ball_uv.npy", np.zeros((4, 2), dtype=np.float32)
    )
    assert (
        client.get(
            "/api/inspection", params={**params, "revision": revision}
        ).status_code
        == 409
    )
    assert client.get("/api/inspection", params=params).status_code == 422
    assert (
        client.get(
            "/api/inspection",
            params={**params, "scene": "../escape", "revision": revision},
        ).status_code
        == 422
    )


def test_only_current_single_object_physical_v1_can_be_reviewed(
    review_root: Path,
) -> None:
    with pytest.raises(ValueError, match="only.*single_object"):
        BLCSDatasetReviewService(review_root, forms=["multi_object"])
    root_meta = review_root / "blcs" / "single_object" / "meta.json"
    meta = json.loads(root_meta.read_text())
    meta["config"]["court_keypoints"]["selector"] = "camera_view_v2"
    root_meta.write_text(json.dumps(meta))
    assert (
        _client(review_root)
        .get("/api/scene", params={"form": "single_object", "scene": "scene_000000"})
        .status_code
        == 422
    )


def test_nonfinite_teacher_fails_before_the_3d_buffer_is_displayed(
    review_root: Path,
) -> None:
    position = np.load(_scene(review_root) / "ball_pos_world.npy")
    position[0, 0] = np.nan
    np.save(_scene(review_root) / "ball_pos_world.npy", position)
    response = _client(review_root).get(
        "/api/scene", params={"form": "single_object", "scene": "scene_000000"}
    )
    assert response.status_code == 422
    assert "finite" in response.text


def test_assets_are_declared_for_wheels_and_shared_assets_are_preserved(
    review_root: Path,
) -> None:
    client = _client(review_root)
    index = client.get("/").text
    assert index.index("blcs-inspection.mjs") < index.index("/static/app.js")
    assert "/static/style.css" in index
    for name in ("blcs-inspection.mjs", "blcs-observation.mjs", "blcs-inspection.css"):
        assert client.get(f"/static/{name}").status_code == 200
    assert client.get("/static/unknown.mjs").status_code == 404
    config = tomllib.loads(
        (Path(__file__).resolve().parents[6] / "pyproject.toml").read_text()
    )
    assert (
        "static/*.mjs"
        in config["tool"]["setuptools"]["package-data"][
            "src.tasks.blcs.visualization.review"
        ]
    )
