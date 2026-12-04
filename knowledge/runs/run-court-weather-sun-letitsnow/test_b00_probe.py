from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from mesh_qa import describe_floor_errors, floor_error_samples, measure, plane_z
from prepare_b00_mpm import b00_domain
from prepare_inputs import SCENE_SHA, VIEW_SHA
from prepare_sds_views import (
    capture_view,
    render_executable,
    reusable_rgb_files,
    validate_render_ids,
)
from verify_sds_inputs import CACHE_SCHEMA, checked_views

from src.synthetic_data_generation.dataset.court.assets import file_sha256
from src.synthetic_data_generation.scene_contract import RigidTransform, SceneCamera


def test_late_probe_preserves_floor_and_inverts_the_north_axis() -> None:
    basis = np.diag([0.2, 0.2, 0.2, 1.0])
    basis[:3, 3] = [1.0, 2.0, 3.0]
    result = b00_domain(
        {
            "schema": "w2_b00_tsdf_plan_v1",
            "view_manifest_sha256": VIEW_SHA,
            "nht_scene_units_per_metre": 0.2,
            "nht_from_court": basis.ravel(),
            "minimum_m": [-2.0, -3.0, 0.0],
            "maximum_m": [4.0, 5.0, 6.0],
        }
    )
    rotation, shift = np.asarray(result["ground_R"]), np.asarray(result["ground_T"])
    np.testing.assert_array_equal(rotation @ basis[:3, 3] + shift, np.zeros(3))
    np.testing.assert_allclose(
        result["bounds_in_ground"], [[-0.4, 0, -1], [0.8, 1.2, 0.6]]
    )


def test_mesh_qa_counts_misses_before_computing_paired_depth_statistics() -> None:
    reference = plane_z(1.0, np.array([-2.0, 0.0, -1.0, -1.0]))
    mesh = np.array([0.25, 0.50, np.inf, 0.75])
    valid = np.array([True, True, True, False])
    data = measure(mesh, reference, valid, 0.2)
    assert (
        data["pixels"],
        data["mesh_hit"],
        data["reference_valid"],
        data["paired"],
    ) == (3, 2, 2, 1)
    assert data["signed_p50_m"] == pytest.approx(-1.25)
    assert data["abs_p95_m"] == pytest.approx(1.25)


def test_floor_comparison_preserves_the_common_pixel_denominator() -> None:
    plane = np.array([2.0, 3.0, 4.0, 6.0])
    mesh = np.array([1.5, np.inf, 4.25, 9.0])
    nht = np.array([2.2, 3.0, np.inf, 8.0])
    pixels = np.array([True, True, True, False])
    errors = floor_error_samples(mesh, nht, plane, pixels, 0.5)
    np.testing.assert_allclose(errors["mesh"], [-1.0, 0.5])
    np.testing.assert_allclose(errors["nht"], [0.4, 0.0])
    np.testing.assert_allclose(errors["paired_mesh"], [-1.0])
    np.testing.assert_allclose(errors["paired_nht"], [0.4])
    assert describe_floor_errors(errors["mesh"], 3)["coverage"] == pytest.approx(2 / 3)
    assert describe_floor_errors(errors["paired_nht"], 3)[
        "signed_p95_m"
    ] == pytest.approx(0.4)


def test_public_nht_command_keeps_path_and_path_lookup_distinct() -> None:
    assert render_executable("nht-render") == "nht-render"
    assert render_executable("/local/bin/nht-render") == Path("/local/bin/nht-render")


def test_capture_rgb_reuse_checks_the_original_camera_and_bytes(tmp_path: Path) -> None:
    rgb = tmp_path / "frame.npy"
    np.save(rgb, np.full((2, 3, 3), 0.25, dtype=np.float32))
    digest = file_sha256(rgb)
    target = {"id": "frame", "width": 3, "height": 2, "K": [4, 0, 1.25], "files": {}}
    manifest = tmp_path / "views.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": "fixed_weather_views_v1",
                "scene_manifest_sha256": SCENE_SHA,
                "mesh_sha256": "historical-proxy",
                "views": [
                    {
                        **target,
                        "files": {
                            "rgb": {"path": rgb.name, "sha256": digest},
                            "proxy_z": {
                                "path": "discarded.npy",
                                "sha256": "historical-depth",
                            },
                        },
                    }
                ],
            }
        )
    )
    receipt = tmp_path / "receipt.json"
    receipt.write_text(
        json.dumps(
            {
                "schema": CACHE_SCHEMA,
                "views_sha256": file_sha256(manifest),
                "capture_view_count": 1,
            }
        )
    )
    receipt_sha = file_sha256(receipt)
    assert reusable_rgb_files(tmp_path, receipt_sha, [target]) == {
        "frame": (rgb, digest)
    }
    with pytest.raises(ValueError, match="Mismatched reuse camera"):
        reusable_rgb_files(tmp_path, receipt_sha, [{**target, "K": [4, 0, 0.25]}])
    np.save(rgb, np.zeros((2, 3, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        reusable_rgb_files(tmp_path, receipt_sha, [target])


def test_resized_capture_uses_disjoint_nht_request_id() -> None:
    pose = np.eye(4)
    pose[:3, 3] = [0.2, -0.4, 1.0]
    captured = SceneCamera(
        "frame_000042",
        42,
        16,
        6,
        (12.0, 0.0, 6.0, 0.0, 10.0, 1.0, 0.0, 0.0, 1.0),
        RigidTransform.from_matrix(pose),
        "/scene/frame_000042.jpg",
    )
    request, row = capture_view(captured, 8, 8, 0.01, 10.0)

    validate_render_ids([request], (captured,))
    with pytest.raises(ValueError, match="collide with observed IDs"):
        validate_render_ids(
            [replace(request, camera_id=captured.camera_id)], (captured,)
        )
    assert (request.camera_id, row["nht_camera_id"], row["id"]) == (
        "w2-sds-frame_000042",
        "w2-sds-frame_000042",
        "frame_000042",
    )
    assert (request.width, request.height, row["support"]) == (8, 3, [0, 2, 8, 5])
    assert request.intrinsics[:6] == (6.0, 0.0, 2.75, 0.0, 5.0, 0.25)
    assert row["K"][5] == 2.25
    np.testing.assert_array_equal(request.camera_to_scene.matrix(), pose)


def test_sds_rejects_a_replaced_capture_manifest(tmp_path: Path) -> None:
    reference = tmp_path / "qa-reference" / "manifest.json"
    reference.parent.mkdir()
    reference.write_text('{"rows": []}')
    views = tmp_path / "views.json"
    views.write_text('{"views": []}')
    receipt = tmp_path / "receipt.json"
    receipt.write_text(
        json.dumps(
            {
                "schema": CACHE_SCHEMA,
                "capture_view_count": 4,
                "calibration_view_count": 32,
                "views_sha256": file_sha256(views),
                "qa_reference_sha256": file_sha256(reference),
            }
        )
    )
    producer_sha = file_sha256(receipt)
    assert checked_views(tmp_path, producer_sha) == views
    views.write_text('{"views": ["replacement"]}')
    with pytest.raises(ValueError, match="SHA-256 mismatch.*views.json"):
        checked_views(tmp_path, producer_sha)
