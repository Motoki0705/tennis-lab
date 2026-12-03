"""The support-interval objective and its sparse placement Jacobian."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_matrix, vstack
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from .temporal import TemporalPlacementConfig

FloatArray: TypeAlias = NDArray[np.float64]
NEAR_PI_RAD = math.radians(1)


def principal_yaw(yaw: FloatArray) -> FloatArray:
    """Return yaw modulo one turn without rounding values already in range."""
    return np.where(
        (-np.pi <= yaw) & (yaw < np.pi), yaw, (yaw + np.pi) % (2 * np.pi) - np.pi
    )


def rotation_steps(yaw: FloatArray, source_rotations: FloatArray) -> FloatArray:
    """Principal rotation vectors of R[t+1] @ R[t].T in court coordinates."""
    if len(yaw) < 2:
        return np.empty((0, 3), np.float64)
    final = Rotation.from_euler("z", yaw[:, None]).as_matrix() @ source_rotations
    relative = final[1:] @ final[:-1].transpose(0, 2, 1)
    return np.asarray(Rotation.from_matrix(relative).as_rotvec(), np.float64)


def _step_yaw_derivatives(steps: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Derivatives of each Log with respect to its earlier and later yaw."""
    z = np.array([0.0, 0.0, 1.0])
    cross = np.cross(steps, z)
    angle = np.linalg.norm(steps, axis=-1)
    angle_sq = angle**2
    coefficient = 1 / 12 + angle_sq / 720 + angle_sq**2 / 30240
    regular = angle >= 1e-3
    half_angle = angle[regular] / 2
    coefficient[regular] = (1 - half_angle / np.tan(half_angle)) / angle_sq[regular]
    # Earlier yaw right-multiplies the relative rotation by Exp(-dz).
    # Later yaw left-multiplies it by Exp(dz). Use the corresponding
    # inverse right/left Jacobians of the principal logarithm.
    common = z + coefficient[:, None] * np.cross(steps, cross)
    return -common - 0.5 * cross, common - 0.5 * cross


@dataclass(frozen=True)
class PlacementNormalization:
    weight_sum: float
    triplets: int
    position_denominator: int
    orientation_denominator: int
    position_residual_factor: float
    orientation_residual_factor: float

    @classmethod
    def from_support(
        cls, weights: FloatArray, fps: float, config: TemporalPlacementConfig
    ) -> PlacementNormalization:
        triplets = max(0, len(weights) - 2)
        orientation_weight = config.resolved_orientation_weight
        position_denominator = triplets * 3
        orientation_denominator = triplets if orientation_weight > 0 else 0
        position_factor = (
            math.sqrt(2 * config.temporal_weight / position_denominator)
            * fps**2
            / config.root_acceleration_sigma
            if position_denominator
            else 0.0
        )
        orientation_factor = (
            math.sqrt(2 * orientation_weight / orientation_denominator)
            * fps**2
            / config.yaw_acceleration_sigma
            if orientation_denominator
            else 0.0
        )
        return cls(
            float(weights.sum()),
            triplets,
            position_denominator,
            orientation_denominator,
            position_factor,
            orientation_factor,
        )


class PlacementObjective:
    def __init__(
        self,
        source: FloatArray,
        target: FloatArray,
        weights: FloatArray,
        fps: float,
        config: TemporalPlacementConfig,
        *,
        source_rotations: FloatArray | None = None,
        normalization: PlacementNormalization | None = None,
        yaw_excess: tuple[float, float] | None = None,
    ) -> None:
        self.count = len(source)
        self.fps = fps
        self.config = config
        self.source_rotations = source_rotations
        self.normalization = normalization or PlacementNormalization.from_support(
            weights, fps, config
        )
        self.frame, joint = np.nonzero(weights > 0)
        self.source = source[self.frame, joint]
        self.target = target[self.frame, joint]
        self.weight = np.sqrt(
            weights[self.frame, joint] / self.normalization.weight_sum
        )
        self.data_rows = 3 * len(self.frame)
        self.rows = np.broadcast_to(
            np.arange(self.data_rows).reshape(-1, 3, 1), (len(self.frame), 3, 4)
        ).ravel()
        self.cols = np.broadcast_to(
            4 * self.frame[:, None, None] + np.arange(4), (len(self.frame), 3, 4)
        ).ravel()
        self.orientation_rows = {"off": 0, "correction_yaw": 1, "final_rotation": 3}[
            config.orientation_mode
        ]
        self.smooth = self._smooth_matrix()
        self.yaw_excess = yaw_excess
        if yaw_excess is not None:
            self.yaw_excess_columns = 4 * np.unique(self.frame)
            limit, sigma = yaw_excess
            self.yaw_excess_limit = limit
            self.yaw_excess_factor = (1 / sigma) / math.sqrt(max(1, len(self.yaw_excess_columns)))

    @property
    def residual_count(self) -> int:
        excess_rows = 0 if self.yaw_excess is None else len(self.yaw_excess_columns)
        return self.data_rows + int(self.smooth.shape[0]) + excess_rows

    def normalization_info(self) -> dict[str, float | int]:
        return {
            **asdict(self.normalization),
            "data_sigma_m": self.config.data_sigma_m,
            "position_weight": self.config.temporal_weight,
            "orientation_weight": self.config.resolved_orientation_weight,
            "root_acceleration_sigma": self.config.root_acceleration_sigma,
            "yaw_acceleration_sigma": self.config.yaw_acceleration_sigma,
            "fps": self.fps,
        }

    def _smooth_matrix(self) -> csr_matrix:
        triplets = max(0, self.count - 2)
        stride = self.orientation_rows + 3
        centers = np.arange(triplets)
        rows: list[int] = []
        cols: list[int] = []
        values: list[float] = []
        components = [
            (
                component,
                self.orientation_rows + component - 1,
                self.normalization.position_residual_factor,
            )
            for component in range(1, 4)
        ]
        if self.config.orientation_mode == "correction_yaw":
            components.insert(0, (0, 0, self.normalization.orientation_residual_factor))
        for component, row_offset, factor in components:
            for shift, sign in ((0, 1.0), (1, -2.0), (2, 1.0)):
                rows.extend((stride * centers + row_offset).tolist())
                cols.extend((4 * (centers + shift) + component).tolist())
                values.extend([factor * sign] * len(centers))
        return csr_matrix(
            (values, (rows, cols)), shape=(stride * triplets, 4 * self.count)
        )

    def _rotation_steps(self, parameters: FloatArray) -> FloatArray:
        if self.source_rotations is None:
            raise ValueError("final_rotation requires source body-to-court rotations")
        return rotation_steps(parameters[::4], self.source_rotations)

    def smooth_residual(self, parameters: FloatArray) -> FloatArray:
        """Time rows by triplet, with rotation components preceding position."""
        smooth = (self.smooth @ parameters).reshape(-1, self.orientation_rows + 3)
        if self.config.orientation_mode == "final_rotation" and len(smooth):
            smooth[:, :3] = (
                np.diff(self._rotation_steps(parameters), axis=0)
                * self.normalization.orientation_residual_factor
            )
        return np.asarray(smooth, np.float64)

    def _smooth_jacobian(self, parameters: FloatArray) -> csr_matrix:
        if self.config.orientation_mode != "final_rotation" or self.count < 3:
            return self.smooth
        earlier, later = _step_yaw_derivatives(self._rotation_steps(parameters))
        values = np.stack((-earlier[:-1], earlier[1:] - later[:-1], later[1:]), axis=-1)
        triplets = np.arange(self.count - 2)
        rows = np.broadcast_to(
            6 * triplets[:, None, None] + np.arange(3)[None, :, None], values.shape
        )
        cols = np.broadcast_to(
            4 * (triplets[:, None, None] + np.arange(3)), values.shape
        )
        jac = csr_matrix(
            (
                (values * self.normalization.orientation_residual_factor).ravel(),
                (rows.ravel(), cols.ravel()),
            ),
            shape=self.smooth.shape,
        )
        return self.smooth + jac

    def _data_terms(
        self, parameters: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        p = parameters.reshape(-1, 4)[self.frame]
        c, s = np.cos(p[:, 0]), np.sin(p[:, 0])
        x = self.source
        rotated = np.stack(
            (c * x[:, 0] - s * x[:, 1], s * x[:, 0] + c * x[:, 1], x[:, 2]), -1
        )
        residual = (rotated + p[:, 1:] - self.target) / self.config.data_sigma_m
        norm = np.sqrt(1 + np.sum(residual**2, -1))
        factor = np.sqrt(2 / (norm + 1))
        return residual, norm, factor, rotated

    def residual(self, parameters: FloatArray) -> FloatArray:
        r, _, factor, _ = self._data_terms(parameters)
        terms = [
            (r * (self.weight * factor)[:, None]).ravel(),
            self.smooth_residual(parameters).ravel(),
        ]
        if self.yaw_excess is not None:
            yaw = principal_yaw(parameters[self.yaw_excess_columns])
            terms.append(
                np.maximum(np.abs(yaw) - self.yaw_excess_limit, 0)
                * self.yaw_excess_factor
            )
        return np.concatenate(terms)

    def jacobian(self, parameters: FloatArray) -> csr_matrix:
        residual, norm, factor, rotated = self._data_terms(parameters)
        radial = (
            np.eye(3)[None]
            - np.einsum("ni,nj->nij", residual, residual)
            / (2 * norm * (norm + 1))[:, None, None]
        )
        yaw_derivative = np.stack(
            (-rotated[:, 1], rotated[:, 0], np.zeros(len(rotated))), -1
        )
        derivative = np.concatenate(
            (
                yaw_derivative[..., None],
                np.broadcast_to(np.eye(3), (len(rotated), 3, 3)),
            ),
            -1,
        )
        values = (radial @ derivative) * (
            self.weight * factor / self.config.data_sigma_m
        )[:, None, None]
        data = coo_matrix(
            (values.ravel(), (self.rows, self.cols)),
            shape=(self.data_rows, 4 * self.count),
        )
        terms = [data, self._smooth_jacobian(parameters)]
        if self.yaw_excess is not None:
            columns = self.yaw_excess_columns
            yaw = principal_yaw(parameters[columns])
            rows = np.flatnonzero(np.abs(yaw) > self.yaw_excess_limit)
            terms.append(
                csr_matrix(
                    (np.sign(yaw[rows]) * self.yaw_excess_factor, (rows, columns[rows])),
                    shape=(len(columns), 4 * self.count),
                )
            )
        return vstack(terms, format="csr")
