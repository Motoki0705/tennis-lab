"""Lens-free views of the Meiji cameras, against angles worked out by hand."""

import numpy as np
import pytest

from src.tasks.mono_scene_fm.multiview.lens import LensCamera
from src.tasks.mono_scene_fm.multiview.rectify import (
    level,
    sampling,
    transfer,
    virtual,
)
from src.utils.geometry.triangulation import PinholeCamera


def lens(name: str, focal: float, rotation: np.ndarray, model="fisheye", k=(0.0, 0.0)):
    K = np.array([[focal, 0, 960], [0, focal, 540], [0, 0, 1.0]])
    centre = np.array([8.7, -18.6, 2.8])
    return LensCamera(PinholeCamera(name, K, rotation, -rotation @ centre), model, k)


def test_a_camera_that_keeps_its_direction_only_changes_scale() -> None:
    camera = lens("cam1", 2100, level(20, 5), model="radial")
    found = transfer(np.array([[1170.0, 498.0]]), camera, virtual(camera))
    # Focal length 2100 to 1050 halves the distance to the centre.
    assert found == pytest.approx(np.array([[1065.0, 519.0]]), abs=1e-6)


def test_fisheye_angle_becomes_its_tangent() -> None:
    camera = lens("cam0", 500, level(-31.5, 9))
    # 60 degrees to the right, then 45 degrees down.
    uv = np.array([[960 + 500 * np.pi / 3, 540], [960, 540 + 500 * np.pi / 4]])
    found = transfer(uv, camera, virtual(camera))
    assert found == pytest.approx(
        np.array([[960 + 1732.0508, 540], [960, 1540]]), abs=1e-3
    )


def test_cam0_turns_about_its_centre_and_marks_what_lies_behind() -> None:
    ahead, behind = (lens("cam0", 500, level(a, 0)) for a in (0, 100))
    view = virtual(ahead)
    centre = np.array([[960.0, 540.0]])
    # +Y seen from azimuth -31.5 and 9 degrees down: right 0.52250, up 0.13338,
    # forward 0.84214, times focal length 1000.
    assert transfer(centre, ahead, view) == pytest.approx(
        np.array([[1580.44, 381.61]]), abs=0.02
    )
    assert np.isnan(transfer(centre, behind, view)).all()
    assert view.center == pytest.approx([8.7, -18.6, 2.8])
    assert view.rotation[0, 2] == 0  # level horizon


def test_the_sampling_table_is_the_inverse_of_the_point_transfer() -> None:
    camera = lens("cam0", 628, level(-28, 21), k=(0.057, -0.018))
    view = virtual(camera)
    table = sampling(camera, view)
    assert table.shape == (1080, 1920, 2)
    x, y = np.array([[40, 700, 1900], [30, 1000, 520]])
    shown = transfer(table[y, x].astype(float), camera, view)
    assert shown == pytest.approx(np.stack([x, y], 1).astype(float), abs=0.01)
