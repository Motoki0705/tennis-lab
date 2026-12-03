"""Verify that the replay used as the baseline represents the published body."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.evaluation.body_placement.heading import heading_difference_rad

BASELINE_POSITION_TOLERANCE_M = 0.001
BASELINE_HEADING_TOLERANCE_DEG = 0.25


@dataclass(frozen=True)
class PlacedBody:
    root_valid: NDArray[np.bool_]
    heading_valid: NDArray[np.bool_]
    mesh_valid: NDArray[np.bool_]
    root_reason: NDArray[np.uint8]
    root_position_m: NDArray[np.float32]
    yaw_rad: NDArray[np.float32]
    heading_rad: NDArray[np.float64]

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, NDArray[Any]]) -> PlacedBody:
        return cls(**{field.name: arrays[field.name] for field in fields(cls)})

    def __post_init__(self) -> None:
        shape = self.mesh_valid.shape
        if (
            len(shape) != 2
            or any(
                mask.shape != shape or mask.dtype != np.bool_
                for mask in (
                    self.root_valid,
                    self.heading_valid,
                    self.mesh_valid,
                )
            )
            or self.root_reason.shape != shape
            or self.root_reason.dtype != np.uint8
            or self.root_position_m.shape != (*shape, 3)
            or self.yaw_rad.shape != shape
            or self.heading_rad.shape != shape
        ):
            raise ValueError(
                "Published body comparison requires matching player/frame fields"
            )
        if (
            not np.isfinite(self.root_position_m[self.root_valid]).all()
            or not np.isfinite(self.yaw_rad[self.heading_valid]).all()
            or np.isinf(self.heading_rad).any()
            or np.any(np.isfinite(self.heading_rad) & ~self.mesh_valid)
        ):
            raise ValueError(
                "Published body comparison requires finite values on valid rows"
            )


def _absolute_angle_degrees(
    replay: NDArray[np.floating],
    public: NDArray[np.floating],
    valid: NDArray[np.bool_],
) -> NDArray[np.float64]:
    return np.rad2deg(np.abs(heading_difference_rad(replay[valid], public[valid])))


@dataclass(frozen=True)
class PublicationDifference:
    counts: dict[str, int]
    root_distance_m: NDArray[np.float64]
    heading_distance_deg: NDArray[np.float64]
    yaw_distance_deg: NDArray[np.float64]

    @classmethod
    def compare(cls, replay: PlacedBody, public: PlacedBody) -> PublicationDifference:
        if replay.mesh_valid.shape != public.mesh_valid.shape:
            raise ValueError(
                "Baseline and published body have different player/frame axes"
            )
        has_heading = np.isfinite(replay.heading_rad)
        public_heading = np.isfinite(public.heading_rad)
        common_root = replay.root_valid & public.root_valid
        root_distance = np.linalg.norm(
            replay.root_position_m[common_root].astype(np.float64)
            - public.root_position_m[common_root],
            axis=-1,
        )
        return cls(
            {
                "root_valid_differences": int(
                    np.count_nonzero(replay.root_valid != public.root_valid)
                ),
                "heading_valid_differences": int(
                    np.count_nonzero(replay.heading_valid != public.heading_valid)
                ),
                "mesh_valid_differences": int(
                    np.count_nonzero(replay.mesh_valid != public.mesh_valid)
                ),
                "root_reason_differences": int(
                    np.count_nonzero(replay.root_reason != public.root_reason)
                ),
                "physical_heading_availability_differences": int(
                    np.count_nonzero(has_heading != public_heading)
                ),
            },
            root_distance,
            _absolute_angle_degrees(
                replay.heading_rad, public.heading_rad, has_heading & public_heading
            ),
            _absolute_angle_degrees(
                replay.yaw_rad,
                public.yaw_rad,
                replay.heading_valid & public.heading_valid,
            ),
        )

    def require_equivalence(self, clip_id: str) -> None:
        differences = ", ".join(
            f"{name}={count}" for name, count in self.counts.items() if count
        )
        if differences:
            raise ValueError(
                f"Baseline differs from the published SceneResult for {clip_id}: {differences}"
            )
        for name, distances, tolerance in (
            ("root position (m)", self.root_distance_m, BASELINE_POSITION_TOLERANCE_M),
            (
                "physical heading (deg)",
                self.heading_distance_deg,
                BASELINE_HEADING_TOLERANCE_DEG,
            ),
            ("scene yaw (deg)", self.yaw_distance_deg, BASELINE_HEADING_TOLERANCE_DEG),
        ):
            maximum = float(distances.max(initial=0))
            if not np.isfinite(maximum) or maximum > tolerance:
                raise ValueError(
                    f"Baseline {name} differs from the published SceneResult for {clip_id}: "
                    f"maximum {maximum:.9g}, tolerance {tolerance:g}"
                )

    @classmethod
    def combine(cls, rows: Sequence[PublicationDifference]) -> PublicationDifference:
        return cls(
            {name: sum(row.counts[name] for row in rows) for name in rows[0].counts},
            np.concatenate([row.root_distance_m for row in rows]),
            np.concatenate([row.heading_distance_deg for row in rows]),
            np.concatenate([row.yaw_distance_deg for row in rows]),
        )

    def report(self) -> dict[str, Any]:
        roots, heading, yaw = (
            self.root_distance_m,
            self.heading_distance_deg,
            self.yaw_distance_deg,
        )
        return {
            **self.counts,
            "common_valid_positions": int(roots.size),
            "position_exact_rows": int(np.count_nonzero(roots == 0)),
            "position_max_m": float(roots.max()) if roots.size else None,
            "position_p95_m": float(np.percentile(roots, 95)) if roots.size else None,
            "common_valid_physical_headings": int(heading.size),
            "heading_max_deg": float(heading.max()) if heading.size else None,
            "heading_p95_deg": float(np.percentile(heading, 95))
            if heading.size
            else None,
            "common_valid_yaws": int(yaw.size),
            "yaw_max_deg": float(yaw.max()) if yaw.size else None,
        }
