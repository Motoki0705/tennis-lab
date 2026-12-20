"""Which views support a 3D point: confidence, image bounds, depth and residual."""

from __future__ import annotations

import numpy as np
import pytest

from src.utils.geometry.reprojection_support import supporting_views
from src.utils.geometry.triangulation import PinholeCamera

_K = np.array([[1000.0, 0.0, 960.0], [0.0, 1000.0, 540.0], [0.0, 0.0, 1.0]])


def _camera(name: str, distance: float) -> PinholeCamera:
    # Looking along +Z from z = -distance: a point at the origin projects to the principal point.
    return PinholeCamera(name, _K, np.eye(3), np.array([0.0, 0.0, distance]))


def test_each_rule_removes_only_its_view() -> None:
    cameras = [_camera(f"cam{i}", 10.0) for i in range(6)]
    point = np.array([[0.1, -0.2, 0.0]])
    exact = np.array([960.0 + 10.0, 540.0 - 20.0])
    observed = np.tile(exact, (6, 1, 1))
    confidence = np.full((6, 1), 0.9)
    confidence[1] = 0.29  # below the confidence floor
    observed[2, 0] += (12.0, 16.0)  # 20 px residual: on the limit
    observed[3, 0] += (12.0, 16.01)  # just beyond the limit
    observed[4, 0] = np.nan  # no observation
    observed[5, 0] = (1920.0, 520.0)  # outside the image, though the residual is small
    cameras[5] = PinholeCamera("cam5", _K, np.eye(3), np.array([9.5, 0.0, 10.0]))  # projects to (1920, 520)
    flags = supporting_views(
        point, cameras, observed, confidence, (1920, 1080), min_confidence=0.30, max_residual_px=20.0,
    )
    assert flags[:, 0].tolist() == [True, False, True, False, False, False]


def test_point_behind_a_camera_is_not_supported() -> None:
    behind = PinholeCamera("back", _K, np.eye(3), np.array([0.0, 0.0, -1.0]))
    point = np.zeros((1, 3))
    observed = np.array([[[960.0, 540.0]]])
    flags = supporting_views(
        point, [behind], observed, np.ones((1, 1)), (1920, 1080), min_confidence=0.3, max_residual_px=20.0,
    )
    assert not flags.any()


def test_leading_axes_are_kept() -> None:
    cameras = [_camera("a", 5.0), _camera("b", 8.0)]
    points = np.zeros((2, 3, 3))
    observed = np.full((2, 2, 3, 2), (960.0, 540.0))
    observed[1, 1, 2] = (0.0, 0.0)
    flags = supporting_views(
        points, cameras, observed, np.ones((2, 2, 3)), (1920, 1080), min_confidence=0.3, max_residual_px=5.0,
    )
    assert flags.shape == (2, 2, 3)
    assert flags.sum() == 11 and not flags[1, 1, 2]


def test_mismatched_shapes_and_limits_are_rejected() -> None:
    cameras = [_camera("a", 5.0)]
    with pytest.raises(ValueError, match=r"\(V, \.\.\., 2\)"):
        supporting_views(np.zeros((2, 3)), cameras, np.zeros((1, 3, 2)), np.ones((1, 2)), (10, 10),
                         min_confidence=0.3, max_residual_px=1.0)
    with pytest.raises(ValueError, match="positive"):
        supporting_views(np.zeros((1, 3)), cameras, np.zeros((1, 1, 2)), np.ones((1, 1)), (10, 10),
                         min_confidence=0.3, max_residual_px=0.0)
