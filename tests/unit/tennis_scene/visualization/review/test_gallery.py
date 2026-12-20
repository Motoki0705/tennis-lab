"""The component gallery renders a declared store read-only, in declared component order."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.tennis_scene.visualization.review.gallery import Review
from tests.support.tennis_scene.visualization.review.gallery_fixtures import (
    gallery_store as gallery_store,
)


def test_gallery_renderers_keep_gaps_on_the_source_frame_axis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    review = Review.__new__(Review)
    review.output, review.frame_count = tmp_path, 5
    captured: dict[str, list[np.ndarray]] = {}
    def capture(path: Path, draw: Callable[[Any], None], **kwargs: Any) -> str:
        fig, ax = plt.subplots()
        try:
            draw(ax)
            captured[path.name] = [np.asarray(line.get_xydata()) for line in ax.lines]
        finally:
            plt.close(fig)
        return path.name
    monkeypatch.setattr("src.tennis_scene.visualization.review.gallery._save_plot", capture)
    valid = np.array([True, True, False, True, False])
    position = np.array([[0., 0., 0.], [1., 1., 1.], [0., 0., 0.], [3., 3., 3.], [0., 0., 0.]])
    review.render_ball_triangulation("ball_triangulation", "", {"ball": {"status": "partial", "trajectory": {
        "positions": position, "valid": valid, "inliers": np.tile(valid, (3, 1)),
    }}})
    review.render_body_placement("body_placement", "", {"players": {"position": position[None], "yaw": np.zeros((1, 5)),
        "root_valid": valid[None], "heading_valid": valid[None], "smpl_valid": np.zeros((1, 5), bool), "vertices_local": None}})
    review.render_scene_assembly("scene_assembly", "", {"player_position": position[None], "player_valid": valid[None],
        "ball_3d": position, "ball_3d_valid": valid, "metadata": {"status": "partial"}})
    features: np.ndarray = np.zeros((4, 1024), np.float32)
    features[:, 0] = [3, 4, 6, 8]
    _, details = review.render_hmr2_features("hmr2_features", "", {"clip_id": "clip-a", "bodies": [
        {"person_id": 9, "camera_id": "cam1", "segments": [
            {"segment_index": 0, "source_frames": np.array([1, 4]), "features": features[:2]},
            {"segment_index": 1, "source_frames": np.array([9, 12]), "features": features[2:]},
        ]},
    ]})
    assert dict(details) == {"clip": "clip-a", "player 9": "cam1; 2 segments; 4 feature frames"}
    norms = captured["hmr2_feature_norms.png"]
    assert len(norms) == 2  # No line joins the two independent temporal segments.
    np.testing.assert_array_equal(norms[0], [[1, 3], [4, 4]])
    np.testing.assert_array_equal(norms[1], [[9, 6], [12, 8]])
    height = captured["ball_triangulation_height.png"][0]
    assert height[:, 0].tolist() == list(range(5))
    assert np.isnan(height[~valid, 1]).all()
    for name in ("body_placement_topdown.png", "scene_assembly_topdown.png"):
        trajectory = captured[name][-1]
        assert trajectory.shape == (5, 2)
        assert np.isnan(trajectory[~valid]).all()
        assert trajectory[0].tolist() == [0., 0.]
