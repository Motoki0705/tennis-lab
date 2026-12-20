"""Tests for strict raw and weighted alignment line heatmaps."""

from __future__ import annotations

import numpy as np
import pytest

from src.synthetic_data_generation.alignment.heatmaps import (
    AlignmentLineHeatmapView,
    aggregate_line_heatmaps,
    rasterize_weighted_view,
    weighted_projection_samples,
)
from tests.support.synthetic_data_generation.alignment_cases.heatmaps_fixtures import (
    _heatmaps,
)


def test_weighted_projection_uses_view_cell_max_then_global_sum() -> None:
    heatmaps = _heatmaps()

    first, _first_weight = rasterize_weighted_view(heatmaps, heatmaps.views[0])
    aggregate = aggregate_line_heatmaps(heatmaps)

    assert heatmaps.raster_shape == (3, 3)
    assert first[0, 0] == pytest.approx(0.25)
    assert first[1, 1] == pytest.approx(0.4)
    assert aggregate.evidence_sum[0, 0] == pytest.approx(0.5)
    assert aggregate.weight_sum[0, 0] == pytest.approx(0.75)
    assert aggregate.view_count[0, 0] == 2
    assert aggregate.mean_probability[0, 0] == pytest.approx(2.0 / 3.0)
    assert aggregate.evidence_sum[2, 2] == 0.0


def test_weighted_projection_samples_expose_positive_common_grid_evidence() -> None:
    points_uv, evidence_weights = weighted_projection_samples(_heatmaps())

    np.testing.assert_array_equal(
        points_uv,
        np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64),
    )
    np.testing.assert_allclose(evidence_weights, (0.5, 0.4), atol=1.0e-7)


def test_line_heatmap_view_rejects_non_positive_proximity_weight() -> None:
    with pytest.raises(ValueError, match="proximity_weights"):
        AlignmentLineHeatmapView(
            camera_id="camera-a",
            input_rgb=np.zeros((4, 6, 3), dtype=np.uint8),
            probability=np.ones((2, 2), dtype=np.float32),
            points_uv=np.asarray(((0.0, 0.0),), dtype=np.float64),
            projected_probabilities=np.asarray((0.8,), dtype=np.float32),
            proximity_weights=np.asarray((0.0,), dtype=np.float64),
            included_in_aggregate=True,
        )
