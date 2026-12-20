from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.tasks.plcs.visualization.review.dataset_service import PLCSDatasetReviewService
from src.tasks.plcs.visualization.review.dataset_web import create_dataset_app
from tests.support.tasks.plcs_inspection import dataset as dataset


def _query(client: TestClient) -> dict[str, str]:
    scene = client.get("/api/scene?form=single_object&scene=scene_000000").json()
    assert "revision" in scene, scene
    return {
        "form": "single_object",
        "scene": "scene_000000",
        "revision": scene["revision"],
    }


def _field(buffer: bytes, document: dict[str, Any], name: str) -> np.ndarray:
    field = document["buffer_fields"][name]
    shape = tuple(int(value) for value in field["shape"])
    values: np.ndarray = np.frombuffer(
        buffer,
        dtype="<f4",
        offset=int(field["byte_offset"]),
        count=int(np.prod(field["shape"])),
    )
    return values.reshape(shape)


def test_buffer_reproduces_saved_observations_and_restores_root_units(
    dataset: tuple[Path, PLCSDatasetReviewService],
) -> None:
    root, service = dataset
    client = TestClient(create_dataset_app(service))
    query = _query(client)
    document = client.get("/api/scene/inspection", params=query).json()
    buffer = client.get("/api/scene/observations", params=query).content
    assert len(buffer) == document["byte_length"]
    np.testing.assert_allclose(
        _field(buffer, document, "root_m"), [[1, 2, 1], [2, 3, 1]], atol=1e-6
    )
    np.testing.assert_array_equal(
        _field(buffer, document, "cam_0_human_uv"),
        np.load(root / "scenes/scene_000000/cam_0_human_kp_uv.npy"),
    )
    assert _field(buffer, document, "cam_0_human_vis")[1].sum() == 0
    assert document["cameras"][0]["human"]["empty_frames"] == 1
    assert document["cameras"][0]["human"]["max_error_px"] == pytest.approx(0)
    assert document["cameras"][0]["human"]["visibility_mismatch_count"] == 0
    assert document["source_splits"] == ["train", "val"]
    assert document["splits"] == ["train"]
    assert document["canonical_shape"] == [2, 17, 3]
    assert document["rgb_available"] is False


@pytest.mark.parametrize(
    "problem",
    [
        "missing",
        "shape",
        "nonfinite",
        "invalid_visibility",
        "heading",
        "canonical",
        "source",
    ],
)
def test_input_errors_are_explicit(
    dataset: tuple[Path, PLCSDatasetReviewService], problem: str
) -> None:
    root, service = dataset
    scene = root / "scenes/scene_000000"
    uv_path = scene / "cam_0_human_kp_uv.npy"
    if problem == "missing":
        uv_path.unlink()
    elif problem == "shape":
        np.save(uv_path, np.zeros((1, 17, 2), dtype=np.float32))
    elif problem == "nonfinite":
        uv = np.load(uv_path)
        uv[0, 0, 0] = np.nan
        np.save(uv_path, uv)
    elif problem == "invalid_visibility":
        np.save(scene / "cam_0_human_kp_vis.npy", np.full((2, 17), 2, dtype=np.int8))
    elif problem == "heading":
        np.save(scene / "rotation.npy", np.zeros((2, 2), dtype=np.float32))
    elif problem == "canonical":
        np.save(scene / "canonical_pose_3d.npy", np.zeros((2, 17, 3), dtype=np.int32))
    else:
        meta_path = scene / "meta.json"
        meta = json.loads(meta_path.read_text())
        meta["motion_source"] = {"unknown": True}
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    client = TestClient(create_dataset_app(service))
    result = client.get("/api/scene/inspection", params=_query(client))
    assert result.status_code == (404 if problem == "missing" else 422)


def test_stale_revision_never_mixes_teacher_and_observations(
    dataset: tuple[Path, PLCSDatasetReviewService],
) -> None:
    root, service = dataset
    client = TestClient(create_dataset_app(service))
    query = _query(client)
    np.save(
        root / "scenes/scene_000000/cam_0_human_kp_uv.npy",
        np.zeros((2, 17, 2), dtype=np.float32),
    )
    assert client.get("/api/scene/inspection", params=query).status_code == 409
    assert client.get("/api/scene/observations", params=query).status_code == 409
