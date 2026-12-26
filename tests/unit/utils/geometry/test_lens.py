"""Lens-free views against angles worked out by hand."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from src.utils.geometry.lens import LensCamera, LensFreeView, LensModel
from src.utils.geometry.triangulation import PinholeCamera

CENTRE = np.array([8.7, -18.6, 2.8])


def looking(azimuth: float, down: float) -> np.ndarray:
    """World to camera with a level horizon, azimuth from +Y towards +X in degrees."""
    a, p = np.radians([azimuth, down])
    forward = np.array([np.sin(a) * np.cos(p), np.cos(a) * np.cos(p), -np.sin(p)])
    right = np.array([np.cos(a), -np.sin(a), 0.0])
    return np.stack([right, np.cross(forward, right), forward])


def pinhole(focal: float, rotation: np.ndarray, name: str = "cam0") -> PinholeCamera:
    K = np.array([[focal, 0, 960], [0, focal, 540], [0, 0, 1.0]])
    return PinholeCamera(name, K, rotation, -rotation @ CENTRE)


def view(
    model: LensModel,
    focal: float,
    to: PinholeCamera,
    k: tuple[float, float] = (0.0, 0.0),
    at: np.ndarray | None = None,
) -> LensFreeView:
    rotation = to.rotation if at is None else at
    return LensFreeView(LensCamera(pinhole(focal, rotation), model, k), to)


def test_a_view_in_the_same_direction_only_changes_the_scale() -> None:
    found = view("radial", 2100, pinhole(1050, looking(20, 5))).points(
        np.array([[1170.0, 498.0]])
    )
    # Focal length 2100 to 1050 halves the distance to the centre.
    assert found == pytest.approx(np.array([[1065.0, 519.0]]), abs=1e-6)


def test_a_fisheye_angle_becomes_its_tangent() -> None:
    # 60 degrees to the right, then 45 degrees down.
    uv = np.array([[960 + 500 * np.pi / 3, 540], [960, 540 + 500 * np.pi / 4]])
    found = view("fisheye", 500, pinhole(1000, looking(-31.5, 9))).points(uv)
    assert found == pytest.approx(
        np.array([[960 + 1732.0508, 540], [960, 1540]]), abs=1e-3
    )


def test_a_radial_coefficient_moves_a_point_by_the_opencv_formula() -> None:
    # Radius 0.5 is drawn at 0.5 * (1 + 0.2 * 0.25) = 0.525 focal lengths.
    found = view("radial", 1000, pinhole(1000, looking(0, 0)), (0.2, 0.0)).points(
        np.array([[960 + 525.0, 540.0]])
    )
    assert found == pytest.approx(np.array([[1460.0, 540.0]]), abs=1e-3)


def test_a_turned_view_marks_what_lies_behind_it() -> None:
    to = pinhole(1000, looking(-31.5, 9))
    centre = np.array([[960.0, 540.0]])
    # +Y seen from azimuth -31.5 and 9 degrees down: right 0.52250, up 0.13338,
    # forward 0.84214, times focal length 1000.
    ahead = view("fisheye", 500, to, at=looking(0, 0)).points(centre)
    assert ahead == pytest.approx(np.array([[1580.44, 381.61]]), abs=0.02)
    behind = view("fisheye", 500, to, at=looking(100, 0)).points(centre)
    assert np.isnan(behind).all()


@pytest.mark.parametrize(
    ("model", "focal", "k"), [("fisheye", 628, (0.057, -0.018)), ("radial", 1050, (-0.04, 0.02))]
)
def test_the_sampling_table_is_the_inverse_of_the_point_transfer(
    model: LensModel, focal: float, k: tuple[float, float]
) -> None:
    """The points go through the lens of OpenCV, and the table through a formula."""
    turn = (-28, 21) if model == "fisheye" else (-31, 10)
    bent = view(model, focal, pinhole(1000, looking(-31.5, 9)), k, looking(*turn))
    table = bent.sampling((1920, 1080))
    assert table.shape == (1080, 1920, 2)
    x, y = np.array([[40, 700, 1900], [30, 1000, 520]])
    shown = bent.points(table[y, x].astype(float))
    assert shown == pytest.approx(np.stack([x, y], 1).astype(float), abs=0.01)


@pytest.mark.parametrize("model", ["fisheye", "radial"])
def test_the_axis_of_the_lens_is_drawn_at_the_principal_point(model: LensModel) -> None:
    bent = view(model, 700, pinhole(1000, looking(12, 3)), (0.05, 0.01))
    assert bent.sampling((1920, 1080))[540, 960] == pytest.approx([960, 540])


def test_cameras_converted_at_once_get_their_own_tables() -> None:
    """The matrix products of OpenBLAS 0.3.30 fail this for about every second table."""
    size = (1920, 1080)
    views = [
        view("radial", focal, pinhole(1000, looking(turn, 9)), (-0.03, 0.01))
        for focal, turn in ((1050, -31.5), (1040, 20.0), (1060, 170.0))
    ]
    alone = [bent.sampling(size) for bent in views]
    with ThreadPoolExecutor(len(views)) as pool:
        for _ in range(2):
            together = pool.map(lambda bent: bent.sampling(size), views)
            for expected, found in zip(alone, together, strict=True):
                np.testing.assert_array_equal(found, expected)


def test_pixels_the_lens_cannot_produce_are_missing() -> None:
    lens = LensCamera(pinhole(1000, looking(0, 0)), "radial", (-0.5, 0.0))
    # r * (1 - 0.5 r^2) never exceeds 0.544, so no ray is drawn at 0.7.
    found = lens.ideal(np.array([[960 + 700.0, 540.0], [np.nan, 1.0], [960.0, 540.0]]))
    assert np.isnan(found[:2]).all()
    assert found[2] == pytest.approx([960.0, 540.0])


def test_a_view_must_keep_the_centre_of_its_camera() -> None:
    lens = LensCamera(pinhole(1000, looking(0, 0)), "radial", (0.0, 0.0))
    moved = PinholeCamera("cam0", lens.pinhole.intrinsic, np.eye(3), np.zeros(3))
    with pytest.raises(ValueError, match="keeps the centre"):
        LensFreeView(lens, moved)
    with pytest.raises(ValueError, match="different cameras"):
        LensFreeView(lens, pinhole(1000, looking(0, 0), "cam1"))
