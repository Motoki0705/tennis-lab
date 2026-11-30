from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.pipeline.components.ball.selection.multiview import (
    MultiviewCandidates,
    MultiviewSelectionConfig,
    select_multiview_candidates,
)
from src.utils.geometry.triangulation import PinholeCamera

SIZE = (320, 180)
K = np.array([[100.0, 0.0, 160.0], [0.0, 80.0, 90.0], [0.0, 0.0, 1.0]])
CAMERAS = tuple(
    PinholeCamera(name, K, np.eye(3), np.array(translation))
    for name, translation in (
        ("a", (1.0, 0.0, 0.0)),
        ("b", (-1.0, 0.0, 0.0)),
        ("c", (0.0, 1.0, 0.0)),
    )
)


def test_multiview_support_prefers_a_lower_rank_and_enforces_the_view_axis() -> None:
    candidate = MultiviewCandidates(
        ("a", "b", "c"),
        SIZE,
        np.array(
            [
                [[[60, 50], [190, 74]]],
                [[[90, 110], [150, 74]]],
                [[[170, 20], [170, 90]]],
            ],
            np.float32,
        ),
        np.tile(np.array([0.85, 0.35], np.float32), (3, 1, 1)),
        np.ones((3, 1, 2), bool),
    )
    cfg = MultiviewSelectionConfig(0.35, 3)
    time = np.array([3.5])
    chosen = select_multiview_candidates(candidate, CAMERAS, time, cfg)
    np.testing.assert_array_equal(chosen[:, 0], [1, 1, 1])
    partial = candidate.valid.copy()
    partial[2, 0, 1] = False
    np.testing.assert_array_equal(
        select_multiview_candidates(
            replace(candidate, valid=partial), CAMERAS, time, cfg
        )[:, 0],
        [-1, -1, -1],
    )
    with pytest.raises(ValueError, match="camera order"):
        select_multiview_candidates(candidate, CAMERAS[::-1], time, cfg)


def test_temporal_support_uses_elapsed_seconds_and_rejects_isolated_peaks() -> None:
    positions = np.array(
        [
            [[4.0, 0.0, 6.0], [0.2, 0.0, 5.0]],
            [[4.0, 0.0, 6.0], [0.5, 0.0, 5.0]],
            [[4.0, 0.0, 6.0], [0.9, 0.0, 5.0]],
        ]
    )
    valid: NDArray[np.bool_] = np.ones((3, 3, 2), bool)
    valid[:, [0, 2], 0] = False
    candidates = MultiviewCandidates(
        ("a", "b", "c"),
        SIZE,
        np.stack([camera.project(positions)[0] for camera in CAMERAS]).astype(
            np.float32
        ),
        np.tile(np.array([0.90, 0.30], np.float32), (3, 3, 1)),
        valid,
    )
    config = MultiviewSelectionConfig(0.2, 3, temporal_support=True)
    times = np.array([9.0, 9.02, 9.04])
    independent = select_multiview_candidates(
        candidates, CAMERAS, times, replace(config, temporal_support=False)
    )
    np.testing.assert_array_equal(independent, np.tile([1, 0, 1], (3, 1)))
    temporal = select_multiview_candidates(candidates, CAMERAS, times, config)
    np.testing.assert_array_equal(temporal, np.ones((3, 3), np.int64))
    fast = select_multiview_candidates(
        candidates, CAMERAS, np.array([9.0, 9.001, 9.002]), config
    )
    np.testing.assert_array_equal(fast, np.full((3, 3), -1, np.int64))
