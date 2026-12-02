from __future__ import annotations

import math
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from qa_anchors import FitSettings, LocalLine, fit_intersection
from qa_metrics import (
    delta_e_00,
    geometry_summary,
    measure_color,
    measure_points,
    read_linear_exr,
)


def crossed_lines(x: float, y: float) -> np.ndarray:
    image_y, image_x = np.indices((96, 128))
    vertical = np.clip(2.5 - np.abs(image_x - x), 0, 1)
    horizontal = np.clip(2.5 - np.abs(image_y - y), 0, 1)
    raster: np.ndarray = 0.12 + 0.7 * np.maximum(vertical, horizontal)
    return raster


def _test_lines() -> list[LocalLine]:
    offsets = [float(offset) for offset in range(6, 25, 2)]
    return [LocalLine(axis, offsets) for axis in ([1.0, 0.0], [0.0, 1.0])]


def test_both_edges_recover_subpixel_shift_at_model_scale() -> None:
    settings = FitSettings()
    origin = [57.0, 49.0]
    lines = _test_lines()
    a0, reason, stripes = fit_intersection(
        crossed_lines(*origin), origin, lines, settings
    )
    assert reason is None and len(stripes) == 2
    assert a0 == pytest.approx(origin, abs=0.01)
    anchor = {
        "projected_xy": origin,
        "a0_xy": a0,
        "physical_index": 0,
        "lines": [asdict(line) for line in lines],
    }
    shifts = [(0, 0), (1.5, 0), (2.5, -1.5)]
    measured = [
        measure_points(
            crossed_lines(origin[0] + dx, origin[1] + dy),
            [anchor],
            settings,
            (128, 96),
            reference_luminance=crossed_lines(*origin),
        )[0]
        for dx, dy in shifts
    ]
    summary = geometry_summary(measured)
    assert measured[2]["vendor_xy"] == pytest.approx([59.5, 47.5], abs=0.14)
    expected_max = math.hypot(2.5, 1.5) * 4
    assert summary["p50_px512"] == pytest.approx(6.0, abs=0.33)
    assert summary["p95_px512"] == pytest.approx(
        0.1 * 6.0 + 0.9 * expected_max, abs=0.45
    )
    assert summary["max_px512"] == pytest.approx(expected_max, abs=0.45)


def test_failed_reference_and_vendor_fits_have_distinct_missing_reasons() -> None:
    reference = {"physical_index": 1, "a0_xy": None, "reason": "behind_camera"}
    measurable = {
        "physical_index": 0,
        "projected_xy": [40, 41],
        "a0_xy": [40, 41],
        "lines": [asdict(line) for line in _test_lines()],
    }
    result = geometry_summary(
        measure_points(
            np.zeros((96, 128)),
            [reference, measurable],
            FitSettings(),
            (128, 96),
            reference_luminance=crossed_lines(40, 41),
        )
    )
    assert result["a0_missing"] == result["vendor_missing"] == 1
    assert result["paired"] == 0 and result["p95_px512"] is None
    assert result["missing_reasons"] == {
        "a0_behind_camera": 1,
        "edge_low_contrast_line_1": 1,
    }


def test_tonemapped_cross_recovers_shift_and_one_erased_line_is_missing() -> None:
    origin = [57.0, 49.0]
    lines = _test_lines()
    a0 = crossed_lines(*origin)
    anchor = {
        "projected_xy": origin,
        "a0_xy": origin,
        "physical_index": 0,
        "lines": [asdict(line) for line in lines],
    }
    shifted = 0.59 * crossed_lines(59.5, 46.5) + 0.16
    measured = measure_points(
        shifted, [anchor], FitSettings(), (128, 96), reference_luminance=a0
    )[0]
    assert measured["vendor_xy"] == pytest.approx([59.5, 46.5], abs=0.15)
    _, x = np.indices(a0.shape)
    vertical_only = 0.12 + 0.7 * np.clip(2.5 - np.abs(x - origin[0]), 0, 1)
    erased = measure_points(
        vertical_only, [anchor], FitSettings(), (128, 96), reference_luminance=a0
    )[0]
    assert erased["vendor_xy"] is None
    assert erased["reason"] is not None


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425),
        ((50, 0, 0), (50, -1, 2), 2.3669),
        ((50, 2.49, -0.001), (50, -2.49, 0.0011), 7.2195),
    ],
)
def test_delta_e_00_matches_published_reference_pairs(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    expected: float,
) -> None:
    assert delta_e_00(a, b) == pytest.approx(expected, abs=5e-5)


def test_quality_counts_invalid_black_and_clipped_pixels_in_fixed_roi() -> None:
    a0 = np.full((2, 2, 3), 0.25)
    vendor = np.array(
        [[[0.0, 0.0, 0.0], [np.nan, 1.2, 0.2]], [[1.2, 0.3, 0.3], [0.25, 0.25, 0.25]]]
    )
    line = np.array([[False, False], [True, False]])
    surface = np.array([[False, True], [False, True]])
    masks = {
        "line_core": line,
        "court_near_line": surface,
        "court-000": np.ones((2, 2), bool),
    }
    evidence = measure_color(
        a0,
        vendor,
        masks,
        ["court_near_line"],
        0.0001,
        {"court_near_line": {"needs_review": False}},
    )
    quality = evidence["raster_quality"]["whole_frame"]
    assert quality["vendor"] == {
        "pixels": 4,
        "nonfinite_pixels": 1,
        "finite_fraction": 0.75,
        "black_fraction": 0.25,
        "clip_low_fraction": 0.25,
        "clip_high_fraction": 0.25,
        "clip_fraction": 0.5,
    }
    assert quality["new_black_fraction"] == 0.25
    patch = evidence["patches"]["court_near_line"]
    assert patch["pixels"] == 2 and patch["paired_pixels"] == 1
    assert patch["delta_e_00"] == 0 and patch["a0_median_y"] == pytest.approx(0.25)


def test_rgb_exr_keeps_channel_order_invalids_and_hdr(tmp_path: Path) -> None:
    path = tmp_path / "sample.exr"
    rgb = np.array(
        [[[0.1, -0.2, 1.3], [np.nan, 0.2, 0.3]], [[0.5, 0.2, 0.0], [0.3, np.inf, 0.1]]],
        dtype="<f4",
    )
    gbr = rgb[..., [1, 2, 0]].transpose(2, 0, 1)
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gbrpf32le",
            "-s",
            "2x2",
            "-i",
            "pipe:0",
            "-c:v",
            "exr",
            "-threads:v",
            "1",
            "-frames:v",
            "1",
            str(path),
        ],
        input=gbr.tobytes(),
        check=True,
    )
    np.testing.assert_array_equal(read_linear_exr(path, (2, 2)), rgb)
