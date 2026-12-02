from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from mesh_qa import measure, plane_z
from prepare_b00_mpm import b00_domain
from prepare_inputs import VIEW_SHA
from prepare_sds_views import render_executable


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


def test_public_nht_command_keeps_path_and_path_lookup_distinct() -> None:
    assert render_executable("nht-render") == "nht-render"
    assert render_executable("/local/bin/nht-render") == Path("/local/bin/nht-render")
