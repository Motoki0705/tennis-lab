"""Keep the saved-render ratio and generation gate independent of CUDA."""

from pathlib import Path

import numpy as np
import pytest
from make_request import write_json
from production_floor_ratio import PASS_SCHEMA, require_ratio_qa
from s1_floor_ratio import (
    EDITED,
    PBR_LUMINANCE_FLOOR,
    REGIONS,
    compose_linear_ratio,
    floor_depth_regions,
    rgb8_to_linear,
)


def test_floor_gate_uses_alpha_camera_depth_and_shadow_support() -> None:
    camera = {
        "height": 2,
        "width": 4,
        "K": np.eye(3).tolist(),
        "R_w2c": np.diag([1, -1, -1]).tolist(),
        "t_w2c": [0, 0, 4],
    }
    receiver = {
        "nht_from_reference_court": np.diag([2, 2, 2, 1]).tolist(),
        "ground_clip_m": [[-0.1, -2.1], [4.1, 0.1]],
        "ground_alignment_q95_m": 0.1,
    }
    y, x = np.mgrid[:2, :4]
    points = np.stack((4 * x, -4 * y, np.zeros_like(x)), axis=-1).astype(np.float32)
    points[0, 2] = [7.5, 0, 0.25]  # 0.125 m above floor on the frozen ray.
    points[1, 1] = [3.85, -3.85, 0.15]  # 0.075 m above floor, within the tolerance.
    support = np.ones((2, 4), dtype=bool)
    support[0, 1] = False
    coverage = np.ones_like(support)
    coverage[1, 0] = False

    regions = floor_depth_regions(points, support, coverage, camera, receiver)

    assert [[REGIONS[idx] for idx in row] for row in regions] == [
        [
            "edited",
            "no_alpha_supported_depth",
            "gsir_depth_off_floor",
            "outside_projected_floor",
        ],
        ["no_shadow_coverage", "edited", "edited", "outside_projected_floor"],
    ]


def test_linear_shading_preserves_unsupported_pixels_and_freezes_dark_denominator() -> (
    None
):
    a0 = np.array([[[70, 85, 105]] * 5], dtype=np.uint8)
    pbr = np.full(a0.shape, 0.1, dtype=np.float32)
    pbr[0, 2] = PBR_LUMINANCE_FLOOR / 2
    relit = pbr * np.array([[[0.5], [2], [10], [2], [1]]], dtype=np.float32)
    floors = np.array([[EDITED, EDITED, EDITED, 0, EDITED]], dtype=np.uint8)

    image, regions, gain = compose_linear_ratio(a0, relit, pbr, floors)

    np.testing.assert_allclose(gain, [[0.5, 2, 1, 1, 1]], atol=1e-7)
    np.testing.assert_allclose(
        rgb8_to_linear(image[:, :2]),
        rgb8_to_linear(a0[:, :2]) * [[[0.5], [2]]],
        atol=0.0025,
    )
    np.testing.assert_array_equal(image[:, 2:], a0[:, 2:])
    assert REGIONS[regions[0, 2]] == "pbr_below_luminance_floor"
    assert regions[0, 3] == floors[0, 3]


def test_generation_requires_receipt_of_this_ratio_plan(tmp_path: Path) -> None:
    directory = tmp_path / "qa"
    with pytest.raises(
        ValueError, match="requires a passing 32-view floor-ratio QA receipt"
    ):
        require_ratio_qa(directory, {}, {}, "current")
    assert not directory.exists()

    write_json(
        directory / "qa-pass.json",
        {
            "schema": PASS_SCHEMA,
            "plan_sha256": "old",
            "passed": True,
            "rule": "old",
        },
    )
    with pytest.raises(ValueError, match="different floor-ratio run"):
        require_ratio_qa(directory, {}, {}, "current")
