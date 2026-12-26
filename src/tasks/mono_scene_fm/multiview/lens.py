"""A pinhole camera behind a two-term lens, in original image pixels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray

from src.utils.geometry.triangulation import PinholeCamera

Array: TypeAlias = NDArray[np.float64]
LensModel: TypeAlias = Literal["radial", "fisheye"]
CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 100, 1e-12)


@dataclass(frozen=True)
class LensCamera:
    """``fisheye`` bends the ray angle, ``radial`` the image radius (OpenCV k1, k2)."""

    pinhole: PinholeCamera
    model: LensModel
    k: tuple[float, float]

    def project(self, points: Array) -> tuple[Array, NDArray[np.bool_]]:
        """Distorted pixels, and whether each point lies in front of the camera."""
        cam = np.asarray(points, np.float64) @ self.pinhole.rotation.T
        cam += self.pinhole.translation
        front = np.isfinite(cam).all(-1) & (cam[:, 2] > 1e-6)
        uv: Array = np.full((len(cam), 2), np.nan)
        if front.any():
            fun = (
                cv2.fisheye.projectPoints
                if self.model == "fisheye"
                else cv2.projectPoints
            )
            zero = np.zeros(3)
            uv[front] = fun(
                cam[front][:, None],
                zero,
                zero,
                self.pinhole.intrinsic,
                np.array([*self.k, 0, 0]),
            )[0].reshape(-1, 2)
        return uv, front

    def filmed(self, uv: Array) -> Array:
        """The reverse of :func:`ideal`."""
        result: Array = np.full(uv.shape, np.nan)
        ok = np.isfinite(uv).all(-1)
        rays = np.linalg.solve(
            self.pinhole.intrinsic, np.c_[uv[ok], np.ones(ok.sum())].T
        )
        eye = PinholeCamera("lens", self.pinhole.intrinsic, np.eye(3), np.zeros(3))
        result[ok] = LensCamera(eye, self.model, self.k).project(rays.T)[0]
        return result

    def ideal(self, uv: Array) -> Array:
        """Pixels of the same rays without the lens. NaN where the lens is not invertible."""
        result: Array = np.full(uv.shape, np.nan)
        ok = np.isfinite(uv).all(-1)
        if not ok.any():
            return result
        K, d = self.pinhole.intrinsic, np.array([*self.k, 0, 0])
        source = uv[ok][:, None]
        if self.model == "fisheye":
            q = cv2.fisheye.undistortPoints(source, K, d, criteria=CRITERIA)
        else:
            q = cv2.undistortPoints(source, K, d, None, None, None, CRITERIA)
        rays = np.c_[q[:, 0], np.ones(len(q))]
        # A wrong root of the lens polynomial does not reproduce the observation.
        back = LensCamera(
            PinholeCamera("lens", K, np.eye(3), np.zeros(3)), self.model, self.k
        ).project(rays)[0]
        good = np.linalg.norm(back - uv[ok], axis=1) < 1e-3
        result[ok] = np.where(good[:, None], (rays @ K.T)[:, :2], np.nan)
        return result
