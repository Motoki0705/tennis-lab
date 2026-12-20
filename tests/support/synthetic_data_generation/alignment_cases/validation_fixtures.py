from __future__ import annotations

import numpy as np

from src.synthetic_data_generation.alignment.contracts import (
    AlignmentEvidence,
)
from src.synthetic_data_generation.alignment.heatmaps import (
    AlignmentLineHeatmaps,
    AlignmentLineHeatmapView,
)
from src.synthetic_data_generation.alignment.line_inputs import input_rgb_sha256


def _line_heatmaps(evidence: AlignmentEvidence) -> AlignmentLineHeatmaps:
    selection = evidence.diagnostics.selection
    projected_counts = {
        item.camera_id: item.projected_line_point_count
        for item in evidence.diagnostics.cameras
    }
    projected_counts.update(
        {
            item.camera_id: item.projected_line_point_count
            for item in selection.excluded_cameras
        }
    )
    measured = {
        item.camera_id: evidence.ground_plane_frame.to_uv(
            evidence.metric_adapter.metric_from_nht_points(item.points_nht_scene)
        )
        for item in evidence.measured_camera_lines
    }
    fit_ids = set(evidence.diagnostics.evaluation.fit_camera_ids)
    views = tuple(
        AlignmentLineHeatmapView(
            camera_id=camera_id,
            input_rgb=np.full((8, 12, 3), index, dtype=np.uint8),
            probability=np.asarray(
                [[0.0, 0.25], [0.5, 1.0]],
                dtype=np.float32,
            ),
            points_uv=measured.get(
                camera_id,
                np.column_stack(
                    (
                        np.linspace(-0.9, 0.9, projected_counts[camera_id]),
                        np.linspace(0.9, -0.9, projected_counts[camera_id]),
                    )
                ).astype(np.float64),
            ),
            projected_probabilities=np.linspace(
                0.5,
                1.0,
                projected_counts[camera_id],
                dtype=np.float32,
            ),
            proximity_weights=np.full(
                projected_counts[camera_id],
                0.8,
                dtype=np.float64,
            ),
            included_in_aggregate=camera_id in fit_ids,
        )
        for index, camera_id in enumerate(selection.camera_prefix_ids)
    )
    return AlignmentLineHeatmaps(
        bounds_uv=evidence.ground_plane_frame.bounds_uv_metres,
        grid_spacing=0.25,
        proximity_scale=0.35,
        proximity_power=2.0,
        input_source="captured_rgb",
        input_provenance={
            "schema": "alignment_line_input_batch_v1",
            "source": "captured_rgb",
            "provenance": {"schema": "test_captured_rgb_v1"},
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
