"""CPU tests for NHT camera Z and the three proxy visibility classes."""

import json
from pathlib import Path

import numpy as np
import pytest
from adapter import HIT, SKY, UNKNOWN, read_proxy_depth, read_shared_proxy
from frozen_views import IMAGE_SIZE, FrozenViews
from proxy import (
    classify,
    export_proxy,
    floor_component_height,
    load_mesh,
    mesh_intersector,
    raycast_camera_z,
    shared_mesh,
    write_mesh,
)

from src.utils.data.image_record_store import file_sha256


@pytest.fixture(autouse=True)
def cpu_mesh_dependencies() -> None:
    pytest.importorskip("embreex.rtcore_scene")
    pytest.importorskip("plyfile")


def rectangles(
    rects: list[tuple[float, float, float, float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    vertices: list[list[float]] = []
    triangles: list[list[int]] = []
    for left, right, top, bottom, z in rects:
        i = len(vertices)
        vertices.extend(
            [[left, top, z], [right, top, z], [right, bottom, z], [left, bottom, z]]
        )
        triangles.extend([[i, i + 1, i + 2], [i, i + 2, i + 3]])
    return np.array(vertices, np.float32), np.array(triangles, np.int32)


def test_rotated_and_translated_camera_returns_axial_z_and_clips_near_surface() -> None:
    vertices, faces = rectangles(
        [
            (-9, 9, -9, 9, -2),
            (-9, 9, -9, 9, 0.015),
            (-9, 9, -9, 9, 3),
        ]
    )
    pose = np.array(
        [[0, 0, 1, 4], [0, 1, 0, 5], [-1, 0, 0, -7], [0, 0, 0, 1]], dtype=float
    )
    world = (vertices @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32)
    scene, mesh = mesh_intersector(world, faces)
    k = np.array([[2, 0.4, 0.7], [0.2, 2, 0.4], [0, 0, 1]])
    depth = raycast_camera_z(scene, 3, 2, k, pose, 0.02, 9.0)
    np.testing.assert_allclose(depth, 3.0, atol=1e-6)
    assert np.isinf(raycast_camera_z(scene, 3, 2, k, pose, 0.02, 2)).all()
    del mesh


def test_pixel_centre_and_hole_in_plane_distinguish_hit_sky_unknown() -> None:
    vertices, faces = rectangles(
        [
            (-2, -0.4, -2, 2, 3),
            (0.4, 2, -2, 2, 3),
            (-0.4, 0.4, -2, -0.4, 3),
            (-0.4, 0.4, 0.4, 2, 3),
            (-9, 9, -9, 9, -2),
        ]
    )
    scene, mesh = mesh_intersector(vertices, faces)
    k = np.array([[3.0, 0, 1], [0, 3, 1], [0, 0, 1]])
    depth = raycast_camera_z(scene, 3, 3, k, np.eye(4), 0.01, 10.0)
    expected = np.full((3, 3), 3.0)
    expected[1, 1] = np.inf
    np.testing.assert_allclose(depth, expected)
    # With edge-coordinate centers, the central ray is x=1.5 and K's cx is 1.5.
    # Accidentally shifting only the sample by +0.5 would strike the 0.4 m rim.
    assert classify(depth, None)[1, 1] == UNKNOWN
    sky = np.asarray(np.isposinf(depth))
    assert classify(depth, sky)[1, 1] == SKY
    assert np.count_nonzero(classify(depth, sky) == HIT) == 8
    with pytest.raises(ValueError, match="overlaps hits"):
        classify(depth, np.ones_like(sky))
    del mesh


def test_ply_faces_and_hash_are_checked(tmp_path: Path) -> None:
    path = tmp_path / "plane.ply"
    path.write_text(
        "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\n"
        "property float z\nelement face 1\nproperty list uchar int vertex_indices\n"
        "end_header\n0 0 2\n1 0 2\n0 1 2\n3 0 1 2\n"
    )
    with pytest.raises(ValueError, match="mesh hash"):
        load_mesh(path, "0" * 64)
    vertices, faces = load_mesh(path, file_sha256(path))
    np.testing.assert_array_equal(vertices[:, 2], [2, 2, 2])
    np.testing.assert_array_equal(faces, [[0, 1, 2]])
    path.write_text(path.read_text().replace("3 0 1 2\n", "4 0 1 2 1\n"))
    with pytest.raises(ValueError, match="triangle mesh"):
        load_mesh(path, file_sha256(path))


def test_floor_cutoff_uses_first_observed_gap_in_the_court() -> None:
    local = np.array(
        [
            [0, 2, 0.01],
            [0, 2, 0.02],
            [0, 2, 0.06],
            [0, 2, 0.10],
            [0, 2, 0.18],
            [0, 0, 0.14],
            [10, 2, 0.14],
        ]
    )
    result = floor_component_height(local, 0.08)
    assert result["cutoff_m"] == pytest.approx(0.12)
    assert result["sample_vertices"] == 5
    assert result["bin_counts"][:5] == [2, 1, 1, 0, 1]


def proxy_geometry() -> dict:
    identity = np.eye(4).ravel().tolist()
    return {
        "near_z": 0.01,
        "far_z": 10.0,
        "nht_scene_units_per_metre": 1.0,
        "court_transforms": {"court-000": identity},
        "vendor_scene": {
            "minimum_m": [-8, -16, 0],
            "maximum_m": [8, 16, 5],
            "nht_from_court": identity,
        },
    }


def test_shared_mesh_uses_full_floor_and_removes_a_face_crossing_the_net() -> None:
    vertices = np.array(
        [
            [0, 2, 0.001],
            [1, 2, 0.002],
            [0, 3, 0.003],
            [-1, -0.03, 0.6],
            [1, 0.03, 0.6],
            [0, 0.03, 0.7],
            [6.397, 0, 0.6],
            [6.400, 0, 0.6],
            [6.397, 0, 0.7],
        ],
        dtype=np.float32,
    )
    faces: np.ndarray = np.arange(9, dtype=np.int32).reshape(3, 3)
    proxy_vertices, proxy_faces, report = shared_mesh(vertices, faces, proxy_geometry())
    assert report["floor_removed_faces"] == 1
    assert report["net_removed_faces"] == 1
    assert report["retained_structure_faces"] == 1
    np.testing.assert_array_equal(proxy_vertices[:3], vertices[6:9])
    np.testing.assert_array_equal(
        proxy_vertices[3:], [[-8, -16, 0], [8, -16, 0], [8, 16, 0], [-8, 16, 0]]
    )
    np.testing.assert_array_equal(proxy_faces, [[0, 1, 2], [3, 4, 5], [3, 5, 6]])


def test_export_preserves_view_id_hash_and_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    mesh = tmp_path / "floor.ply"
    write_mesh(
        mesh,
        np.array(
            [
                [0, 2, 0.001],
                [1, 2, 0.002],
                [0, 3, 0.003],
                [-2, -1, 3],
                [2, -1, 3],
                [0, 1, 3],
            ],
            dtype=np.float32,
        ),
        np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32),
    )
    key = "2" * 64
    row = {
        "base_sample_id": key,
        "sample_id": f"B00:{key}",
        "a0_jpeg": {"sha256": "3" * 64},
        "camera": {
            "camera_id": key,
            "width": 959,
            "height": 539,
            "intrinsics": [400, 0, 479, 0, 400, 269, 0, 0, 1],
        },
        "camera_to_nht_scene": np.eye(4).ravel().tolist(),
    }
    views = FrozenViews(inputs, "1" * 64, {"samples": {"calibration": [row]}})
    geometry = proxy_geometry()
    monkeypatch.setattr("proxy.scene_geometry", lambda *args: geometry)
    exported = export_proxy(
        views,
        tmp_path,
        mesh,
        file_sha256(mesh),
        ["calibration"],
        tmp_path / "result",
        None,
    )
    manifest = read_shared_proxy(exported, views, geometry)
    assert manifest["kind"] == "verified_static_geometry"
    assert manifest["source_mesh_sha256"] == file_sha256(mesh)
    assert manifest["mesh_sha256"] != manifest["source_mesh_sha256"]
    assert list(manifest["views"]) == [key]
    record = manifest["views"][key]
    depth_path, depth = read_proxy_depth(exported, manifest, key, IMAGE_SIZE)
    assert file_sha256(depth_path) == record["sha256"]
    assert depth.shape == IMAGE_SIZE[::-1]
    assert depth[269, 479] == pytest.approx(3)
    assert np.isposinf(depth[0, 0])
    assert 0 < record["coverage"] < 1 and record["pixels"]["sky"] == 0
    exported.write_text(json.dumps({**manifest, "miss_policy": None}))
    with pytest.raises(ValueError, match="W1 requires the frozen W1/W2"):
        read_shared_proxy(exported, views, geometry)
