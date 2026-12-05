"""Check the shared camera projection used by hitter audit overlays."""

from __future__ import annotations

import numpy as np

from src.tennis_scene.analytics.hitter_audit import _pixels
from src.tennis_scene.visualization.blender.export.camera import PinholeCamera


def test_audit_projects_only_visible_points_in_front_of_camera() -> None:
    camera = PinholeCamera(
        K=np.array([[80.0, 0.0, 64.0], [0.0, 80.0, 48.0], [0.0, 0.0, 1.0]]),
        R=np.eye(3),
        t=np.array([1.0, -1.0, 2.0]),
        width=128,
        height=96,
    )
    points = np.array(
        [
            [1.5, 2.25, 3.0],  # Visible after applying the camera translation.
            [8.0, 0.0, 3.0],  # Projects beyond the right edge.
            [0.0, 0.0, -3.0],  # Behind the camera.
            [-1.0, 1.0, 3.0],  # Projects to the image center but is masked.
            [np.nan, 1.0, 3.0],
        ],
        dtype=np.float32,
    )

    pixels, visible = _pixels(camera, points, np.array([True, True, True, False, True]))

    np.testing.assert_array_equal(visible, [True, False, False, False, False])
    np.testing.assert_array_equal(pixels[visible], [[104, 68]])
