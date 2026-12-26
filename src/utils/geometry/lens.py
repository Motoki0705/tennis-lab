"""A pinhole camera behind a two-term lens, and the lens-free view of the same camera.

Everything else in the repository projects with ``K [R | t]`` only. A picture that a
lens bends has to become a :class:`LensFreeView` picture first, and 2D annotations
made on the bent picture move with :meth:`LensFreeView.points`. The centre of the
camera stays, so the new picture is a true pinhole view even if it also turns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray

from src.utils.geometry.triangulation import PinholeCamera

Array: TypeAlias = NDArray[np.float64]
LensModel: TypeAlias = Literal["radial", "fisheye"]
LENS_MODELS: tuple[LensModel, ...] = ("radial", "fisheye")
_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 100, 1e-12)
_ROUND_TRIP_PX = 1e-3


def _turned(points: Array, matrix: Array) -> Array:
    """``points @ matrix.T`` without OpenBLAS.

    OpenBLAS before 0.3.34 mixes up rows of large products if several threads call it
    at once, and the cameras of a clip are converted at once.
    """
    result: Array = np.einsum("...j,ij->...i", points, matrix)
    return result


@dataclass(frozen=True)
class LensCamera:
    """``fisheye`` bends the ray angle, ``radial`` the image radius (OpenCV k1, k2)."""

    pinhole: PinholeCamera
    model: LensModel
    k: tuple[float, float]

    def __post_init__(self) -> None:
        if self.model not in LENS_MODELS:
            raise ValueError(f"Unknown lens model: {self.model!r}")
        if len(self.k) != 2 or not np.isfinite(self.k).all():
            raise ValueError("A lens needs two finite coefficients")

    def project(self, points: Array) -> tuple[Array, NDArray[np.bool_]]:
        """Bent pixels [N, 2], and whether each point lies in front of the camera."""
        cam = _turned(np.asarray(points, np.float64), self.pinhole.rotation)
        cam += self.pinhole.translation
        front = np.isfinite(cam).all(-1) & (cam[:, 2] > 1e-6)
        K, (k1, k2) = self.pinhole.intrinsic, self.k
        # The formulas of cv2.projectPoints and cv2.fisheye.projectPoints. OpenCV also
        # derives them, which takes most of the time for all pixels of a picture.
        x, y = (cam[front, :2] / cam[front, 2:]).T
        r2 = x * x + y * y
        if self.model == "fisheye":
            r = np.sqrt(r2)
            angle = np.arctan(r)
            a2 = angle * angle
            bent = angle * (1 + a2 * (k1 + k2 * a2))
            scale = np.divide(bent, r, out=np.ones_like(r), where=r > 1e-8)
        else:
            scale = 1 + r2 * (k1 + k2 * r2)
        uv: Array = np.full((len(cam), 2), np.nan)
        uv[front, 0] = K[0, 0] * x * scale + K[0, 2]
        uv[front, 1] = K[1, 1] * y * scale + K[1, 2]
        return uv, front

    def ideal(self, uv: Array) -> Array:
        """Pixels of the same rays without the lens. NaN where the lens is not invertible."""
        result: Array = np.full(uv.shape, np.nan)
        ok = np.isfinite(uv).all(-1)
        if not ok.any():
            return result
        K, d = self.pinhole.intrinsic, np.array([*self.k, 0, 0])
        source = uv[ok][:, None]
        if self.model == "fisheye":
            q = cv2.fisheye.undistortPoints(source, K, d, criteria=_CRITERIA)
        else:
            q = cv2.undistortPoints(source, K, d, None, None, None, _CRITERIA)
        rays = np.c_[q[:, 0], np.ones(len(q))]
        # A wrong root of the lens polynomial does not reproduce the observation.
        back = LensCamera(
            PinholeCamera("lens", K, np.eye(3), np.zeros(3)), self.model, self.k
        ).project(rays)[0]
        good = np.linalg.norm(back - uv[ok], axis=1) < _ROUND_TRIP_PX
        result[ok] = np.where(good[:, None], _turned(rays, K)[:, :2], np.nan)
        return result


@dataclass(frozen=True)
class LensFreeView:
    """A pinhole picture taken from the centre of a lens camera."""

    lens: LensCamera
    view: PinholeCamera

    def __post_init__(self) -> None:
        if self.view.camera_id != self.lens.pinhole.camera_id:
            raise ValueError("The lens and the view belong to different cameras")
        if not np.allclose(self.view.center, self.lens.pinhole.center, atol=1e-6):
            raise ValueError("A lens-free view keeps the centre of its camera")

    def points(self, uv: Array) -> Array:
        """Pixels [N, 2] of the bent picture in the view. NaN if they are not on it."""
        K = self.lens.pinhole.intrinsic
        ideal = np.c_[self.lens.ideal(uv), np.ones(len(uv))]
        turn = self.view.rotation @ self.lens.pinhole.rotation.T
        ray = _turned(ideal, self.view.intrinsic @ turn @ np.linalg.inv(K))
        with np.errstate(invalid="ignore", divide="ignore"):
            result: Array = np.where(ray[:, 2:] > 0, ray[:, :2] / ray[:, 2:], np.nan)
        return result

    def sampling(self, size: tuple[int, int]) -> NDArray[np.float32]:
        """Pixel of the bent picture [height, width, 2] shown at every pixel of the view."""
        u, v = np.meshgrid(*(np.arange(n, dtype=float) for n in size))
        pixels = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3)
        rays = _turned(
            pixels, self.view.rotation.T @ np.linalg.inv(self.view.intrinsic)
        )
        uv, front = self.lens.project(self.view.center + rays)
        if not front.all():
            raise ValueError("The view looks behind the lens camera")
        return uv.reshape(*size[::-1], 2).astype(np.float32)


__all__ = ["LENS_MODELS", "LensCamera", "LensFreeView", "LensModel"]
