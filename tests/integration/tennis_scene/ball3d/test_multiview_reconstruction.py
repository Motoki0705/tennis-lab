import numpy as np

from src.tennis_scene.pipeline.components.ball.ball_reconstruction import (
    reconstruct_ball,
)
from src.tennis_scene.pipeline.components.ball.selection.multiview import (
    MultiviewCandidates,
    MultiviewSelectionConfig,
    select_multiview_candidates,
)
from src.utils.geometry.triangulation import PinholeCamera


def test_reconstruction_gets_only_the_selected_peaks_and_preserves_gaps() -> None:
    k = np.array([[100.0, 0.0, 160.0], [0.0, 80.0, 90.0], [0.0, 0.0, 1.0]])
    cameras = (
        PinholeCamera("a", k, np.eye(3), np.array([1.0, 0.0, 0.0])),
        PinholeCamera("b", k, np.eye(3), np.array([-1.0, 0.0, 0.0])),
    )
    xy = np.tile(np.array([[[[190, 74]]], [[[150, 74]]]], np.float32), (1, 6, 1, 1))
    valid = np.ones(xy.shape[:-1], bool)
    valid[1, 2, 0] = False
    candidates = MultiviewCandidates(
        ("a", "b"), (320, 180), xy, np.full(xy.shape[:-1], 0.3, np.float32), valid
    )
    chosen = select_multiview_candidates(
        candidates, cameras, np.arange(6) / 60.0, MultiviewSelectionConfig(0.2, 2)
    )
    observations = candidates.observations(chosen)
    result = reconstruct_ball(observations, cameras, fps=60.0, reprojection_px=20.0 / 6)

    np.testing.assert_array_equal(result.trajectory.valid, [1, 1, 0, 1, 1, 1])
    np.testing.assert_array_equal(observations.visibility[0, :, 2, 0], [False, False])
    np.testing.assert_allclose(
        result.trajectory.positions[[0, 1, 3, 4, 5]],
        np.tile([0.5, -1.0, 5.0], (5, 1)),
        atol=1e-6,
    )
    np.testing.assert_array_equal(result.trajectory.positions[2], [0.0, 0.0, 0.0])
