from __future__ import annotations

import numpy as np

from src.synthetic_data_generation.alignment.heatmaps import (
    AlignmentLineHeatmaps,
    AlignmentLineHeatmapView,
)
from src.synthetic_data_generation.alignment.line_inputs import input_rgb_sha256


def _heatmaps() -> AlignmentLineHeatmaps:
    views = (
        AlignmentLineHeatmapView(
            camera_id="camera-a",
            input_rgb=np.full((4, 6, 3), 32, dtype=np.uint8),
            probability=np.asarray(((0.0, 0.5), (0.75, 1.0)), dtype=np.float32),
            points_uv=np.asarray(
                ((0.1, 0.1), (0.2, 0.2), (1.1, 1.1)), dtype=np.float64
            ),
            projected_probabilities=np.asarray((0.5, 0.9, 0.8), dtype=np.float32),
            proximity_weights=np.asarray((0.5, 0.25, 0.5), dtype=np.float64),
            included_in_aggregate=True,
        ),
        AlignmentLineHeatmapView(
            camera_id="camera-b",
            input_rgb=np.full((4, 6, 3), 96, dtype=np.uint8),
            probability=np.asarray(
                ((0.1, 0.2, 0.3), (0.4, 0.5, 0.6)), dtype=np.float32
            ),
            points_uv=np.asarray(((0.4, 0.4),), dtype=np.float64),
            projected_probabilities=np.asarray((1.0,), dtype=np.float32),
            proximity_weights=np.asarray((0.25,), dtype=np.float64),
            included_in_aggregate=True,
        ),
        AlignmentLineHeatmapView(
            camera_id="camera-excluded",
            input_rgb=np.full((4, 6, 3), 160, dtype=np.uint8),
            probability=np.asarray(((0.0, 0.0), (0.0, 1.0)), dtype=np.float32),
            points_uv=np.asarray(((2.0, 2.0),), dtype=np.float64),
            projected_probabilities=np.asarray((1.0,), dtype=np.float32),
            proximity_weights=np.asarray((1.0,), dtype=np.float64),
            included_in_aggregate=False,
        ),
    )
    return AlignmentLineHeatmaps(
        bounds_uv=(0.0, 2.0, 0.0, 2.0),
        grid_spacing=1.0,
        proximity_scale=0.35,
        proximity_power=2.0,
        input_source="nht_rendered_rgb",
        input_provenance={
            "schema": "alignment_line_input_batch_v1",
            "source": "nht_rendered_rgb",
            "provenance": {"schema": "test_nht_render_v1"},
            "views": [
                {
                    "camera_id": view.camera_id,
                    "input_rgb_sha256": input_rgb_sha256(view.input_rgb),
                }
                for view in views
            ],
        },
        views=views,
    )
