"""CPU tests for the actual COLMAP and synthetic camera boundaries."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from prepare_scene import (
    CapturedImage,
    new_output,
    synthetic_camera,
    verify_projections,
    write_colmap,
)

from src.synthetic_data_generation.alignment.contracts import MetricSceneAdapter
from src.synthetic_data_generation.scene_contract import RigidTransform, SceneCamera

K = (481.0, 0.0, 421.25, 0.0, 613.0, 267.5, 0.0, 0.0, 1.0)
# 90 degrees about Y, with scale and translation. The input camera has a
# different, nonsymmetric orientation.
NHT_FROM_METRIC = np.array(
    [[0, 0, 0.125, 1.25], [0, 0.125, 0, -0.5], [-0.125, 0, 0, 2], [0, 0, 0, 1]]
)
METRIC_CAMERA = np.array([[0, -1, 0, 2], [0, 0, -1, 3], [1, 0, 0, 4], [0, 0, 0, 1]])
NHT_CAMERA = np.array(
    [[1, 0, 0, 1.75], [0, 0, -1, -0.125], [0, 1, 0, 1.75], [0, 0, 0, 1]]
)
POINTS = np.array(
    [
        [2, -2.125, 2.25, 0, 0.25, 1],
        [1.25, -4.125, 1.5, 1, 0, 1],
        [1.75, 0.875, 1.75, 0.25, 0, 0],
    ],
    dtype=np.float64,
)


def _camera(pose: np.ndarray) -> SceneCamera:
    return SceneCamera(
        camera_id="camera",
        source_frame_index=17,
        width=959,
        height=539,
        intrinsics=K,
        camera_to_scene=RigidTransform.from_matrix(pose),
        image_path="camera.png",
    )


def test_colmap_writes_independent_pixel_and_depth_values(tmp_path: Path) -> None:
    adapter = MetricSceneAdapter.from_nht_scene_from_metric_scene(NHT_FROM_METRIC)
    capture = CapturedImage(
        _camera(
            adapter.nht_from_metric_camera(
                _camera(METRIC_CAMERA).camera_to_scene
            ).matrix()
        ),
        "camera.png",
        "validation",
        {},
    )
    sparse = tmp_path / "sparse/0"
    write_colmap(sparse, [capture], POINTS)

    camera_data = (sparse / "cameras.txt").read_text().splitlines()[1].split()
    assert camera_data == [
        "1",
        "PINHOLE",
        "959",
        "539",
        "481",
        "613",
        "421.25",
        "267.5",
    ]
    first, second = (sparse / "images.txt").read_text().splitlines()[2:]
    assert second == ""
    image_id, *pose, camera_id, name = first.split()
    assert (image_id, camera_id, name) == ("1", "1", "camera.png")
    w, x, y, z, tx, ty, tz = map(float, pose)
    assert w == pytest.approx(math.sqrt(0.5))
    np.testing.assert_allclose([x, y, z], [-math.sqrt(0.5), 0, 0], atol=1e-14)
    text_points = np.loadtxt(sparse / "points3D.txt")
    np.testing.assert_array_equal(text_points[:, 1:4], POINTS[:, :3])
    p = text_points[0, 1:4]
    q = np.array([x, y, z])
    p_camera = p + 2 * np.cross(q, w * p + np.cross(q, p)) + [tx, ty, tz]
    assert p_camera[2] == pytest.approx(2.0, abs=1e-13)
    fx, fy, cx, cy = map(float, camera_data[4:])
    uv = [fx * p_camera[0] / p_camera[2] + cx, fy * p_camera[1] / p_camera[2] + cy]
    np.testing.assert_allclose(uv, [481.375, 420.75], rtol=0, atol=1e-12)
    assert verify_projections(sparse, [capture], POINTS[:, :3])["in_frame_pairs"] == 2
    header, data = (sparse / "points3D.ply").read_bytes().split(b"end_header\n")
    assert b"format binary_little_endian 1.0" in header
    assert len(data) == 27 * len(POINTS)
    np.testing.assert_array_equal(np.frombuffer(data[:24], dtype="<f4"), [*p, 0, 0, 0])
    assert list(data[24:27]) == [0, 64, 255]

    # A stale K attached to a cropped raster must not pass the source check.
    camera_file = sparse / "cameras.txt"
    camera_file.write_text(camera_file.read_text().replace("959 539", "899 539"))
    with pytest.raises(ValueError, match="raster or calibration changed"):
        verify_projections(sparse, [capture], POINTS[:, :3])


def test_synthetic_pose_uses_frozen_nht_and_rejects_inconsistent_metric_pose() -> None:
    adapter = MetricSceneAdapter.from_nht_scene_from_metric_scene(NHT_FROM_METRIC)
    row = {
        "base_sample_id": "camera",
        "camera": _camera(METRIC_CAMERA).to_dict(),
        "camera_to_nht_scene": NHT_CAMERA.ravel().tolist(),
        "target_court": {"binding": {"court_instance_id": "court-000"}},
    }
    payload = synthetic_camera(row, adapter)
    assert payload["base_sample_id"] == "camera"
    assert [payload["width"], payload["height"]] == [959, 539]
    np.testing.assert_array_equal(payload["K"], np.asarray(K).reshape(3, 3))
    np.testing.assert_array_equal(payload["R_w2c"], [[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    np.testing.assert_array_equal(payload["t_w2c"], [-1.75, -1.75, -0.125])

    transposed = NHT_CAMERA.copy()
    transposed[:3, :3] = NHT_CAMERA[:3, :3].T
    row["camera_to_nht_scene"] = transposed.ravel().tolist()
    with pytest.raises(ValueError, match="differs from the metric pose"):
        synthetic_camera(row, adapter)

    reflected = NHT_CAMERA.copy()
    reflected[:3, 0] *= -1
    row["camera_to_nht_scene"] = reflected.ravel().tolist()
    with pytest.raises(ValueError):
        synthetic_camera(row, adapter)

    scaled = NHT_CAMERA.copy()
    scaled[:3, :3] *= 0.125
    row["camera_to_nht_scene"] = scaled.ravel().tolist()
    with pytest.raises(ValueError):
        synthetic_camera(row, adapter)

    row["camera_to_nht_scene"] = NHT_CAMERA.ravel().tolist()
    row["camera"]["width"] = 899
    with pytest.raises(ValueError, match="Unexpected synthetic raster"):
        synthetic_camera(row, adapter)


def test_failed_output_is_retryable_and_completed_output_is_immutable(
    tmp_path: Path,
) -> None:
    output = tmp_path / "bundle"
    with pytest.raises(RuntimeError), new_output(output) as stage:
        (stage / "data").write_text("incomplete")
        raise RuntimeError("writing failed")
    assert not output.exists()
    with new_output(output) as stage:
        (stage / "data").write_text("complete")
    with pytest.raises(FileExistsError), new_output(output):
        pytest.fail("entered an existing output")
    assert (output / "data").read_text() == "complete"
