"""Verify the NHT depth gate and the A2-specific production guard on CPU."""

from pathlib import Path

import numpy as np
import pytest
from make_request import write_json
from production_floor_irradiance import GATE_SCHEMA, require_irradiance_qa
from s1_floor_irradiance import EDITED, REGIONS, apply_floor_irradiance, floor_receivers
from s1_floor_ratio import rgb8_to_linear


def test_nht_depth_checks_membership_at_the_pixel_center_on_the_frozen_plane() -> None:
    camera = {
        "height": 1,
        "width": 4,
        "K": np.eye(3),
        "R_w2c": np.diag([1, -1, -1]),
        "t_w2c": [0, 0, 4],
    }
    receiver = {
        "nht_from_reference_court": np.diag([2, 2, 2, 1]),
        "ground_clip_m": [[0, -2], [6, 2]],
        "ground_alignment_q95_m": 0.18768019781587078,
    }
    depth = np.array([[[3.8], [0], [3], [4]]], dtype=np.float32)

    points, regions = floor_receivers(depth, camera, receiver)

    np.testing.assert_array_equal(points, [[2, -2, 0]])
    assert [REGIONS[i] for i in regions[0]] == [
        "edited",
        "no_nht_depth",
        "nht_depth_off_floor",
        "outside_projected_floor",
    ]


def test_irradiance_applies_only_to_supported_receivers_with_a_measured_denominator() -> (
    None
):
    a0 = np.full((1, 6, 3), 100, dtype=np.uint8)
    regions = np.array([[0, EDITED, EDITED, EDITED, EDITED, EDITED]], dtype=np.uint8)
    result = {
        "capture": np.array(
            [[0.4] * 3, [0.4] * 3, [0.1] * 3, [0.001] * 3, [0.1] * 3], dtype=np.float32
        ),
        "relit": np.full((5, 3), 0.2, dtype=np.float32),
        "ambient_coverage": np.array([True, False, True, True, True]),
        "shadow_coverage": np.array([True, True, False, True, True]),
    }
    image, tags, ratios = apply_floor_irradiance(a0, regions, result)

    np.testing.assert_allclose(ratios, [0.5, 2])
    np.testing.assert_array_equal(image[:, [0, 2, 3, 4]], a0[:, [0, 2, 3, 4]])
    np.testing.assert_allclose(
        rgb8_to_linear(image[:, [1, 5]]),
        rgb8_to_linear(a0[:, [1, 5]]) * [[[0.5], [2]]],
        atol=0.003,
    )
    assert [REGIONS[i] for i in tags[0]] == [
        "outside_projected_floor",
        "edited",
        "outside_ao_volume",
        "no_shadow_coverage",
        "capture_below_luminance_floor",
        "edited",
    ]


def test_reject_a1_receipt_or_missing_gate_before_a2_generation(tmp_path: Path) -> None:
    qa = tmp_path / "qa"
    with pytest.raises(ValueError, match="requires a passing A2"):
        require_irradiance_qa(qa, "a2", {}, {})
    assert not qa.exists()
    write_json(
        qa / "qa-pass.json",
        {
            "schema": GATE_SCHEMA,
            "plan_sha256": "a1",
            "rule": "gsir_linear_ratio_on_a0_floor_v1",
            "passed": True,
        },
    )
    with pytest.raises(ValueError, match="does not identify this A2 plan"):
        require_irradiance_qa(qa, "a2", {}, {})
