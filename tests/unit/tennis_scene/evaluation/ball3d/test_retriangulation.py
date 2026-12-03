from dataclasses import replace

import numpy as np
import pytest

from src.tennis_scene.evaluation.ball3d.retriangulation import BallFitInput
from src.utils.geometry.triangulation import PinholeCamera, PointRejection


def _input() -> BallFitInput:
    # Camera centres x=0, +1 and -1 with fx=200 and principal point x=160.
    # At (1, 2, 10) that gives x=180, 160, 200 and y=120 for every camera.
    intrinsic = np.array([[200.0, 0, 160], [0, 150, 90], [0, 0, 1]])
    ids = ("left", "middle", "right")
    cameras = tuple(
        PinholeCamera(camera, intrinsic, np.eye(3), np.array([dx, 0, 0]))
        for camera, dx in zip(ids, (0.0, -1.0, 1.0), strict=True)
    )
    return BallFitInput(
        ids,
        cameras,
        (320, 180),
        np.array([[[180, 120]], [[160, 120]], [[200, 120]]], dtype=np.float32),
        np.ones((3, 1), dtype=np.bool_),
    )


def test_retriangulation_replaces_pixels_and_keeps_only_supplied_views() -> None:
    source = _input()
    first = source.fit(source.uv_px, source.usable)
    np.testing.assert_allclose(first.trajectory.positions, [[1, 2, 10]], atol=1e-5)
    available = np.array([[True], [True], [False]])
    # Same x disparity, new centre position. The third view cannot influence it.
    edited = np.array([[[200, 120]], [[180, 120]], [[0, 0]]], dtype=np.float32)
    replay = source.fit(edited, available)
    np.testing.assert_allclose(replay.trajectory.positions, [[2, 2, 10]], atol=1e-5)
    np.testing.assert_array_equal(replay.trajectory.inliers, available)

    edited[1, 0, 0] = 320
    missing = source.fit(edited, available)
    np.testing.assert_array_equal(missing.visibility[:, 0], [True, False, False])
    assert not missing.trajectory.valid[0]
    assert missing.trajectory.reasons[0] == PointRejection.INSUFFICIENT_VIEWS
    np.testing.assert_array_equal(missing.trajectory.positions, [[0, 0, 0]])
    np.testing.assert_array_equal(source.uv_px[:, 0, 0], [180, 160, 200])


def test_retriangulation_rejects_misordered_cameras_and_nonfinite_samples() -> None:
    source = _input()
    with pytest.raises(ValueError, match="camera axis"):
        replace(source, cameras=source.cameras[::-1])
    pixels = source.uv_px.copy()
    pixels[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite supplied pixels"):
        source.fit(pixels, source.usable)
