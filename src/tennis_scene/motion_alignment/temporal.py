"""CPU COCO17 placement: fixed articulation/scale, temporal position and yaw."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from enum import IntEnum
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.motion_alignment.configuration import (
    GVHMR_FLIP_REFIT_FIELDS,
    PLACEMENT_FLOAT_FIELDS,
    PLACEMENT_INT_FIELDS,
)

from .temporal_objective import FloatArray, PlacementObjective
from .temporal_solver import solve_fixed_endpoint, solve_placement

BODY_EDGES = (
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)


class PlacementRejection(IntEnum):
    INSUFFICIENT_JOINTS = 101
    UNOBSERVABLE_YAW = 102
    INSUFFICIENT_SCALE = 103
    SCALE_OUT_OF_RANGE = 104
    SOLVER_FAILED = 105


@dataclass(frozen=True)
class TemporalPlacementConfig:
    data_sigma_m: float = 0.1
    root_acceleration_sigma: float = 10.0
    yaw_acceleration_sigma: float = 20.0
    temporal_weight: float = 0.05
    min_joints: int = 5
    min_scale_pairs: int = 6
    min_scale: float = 0.7
    max_scale: float = 1.4
    max_reprojection_rms_px: float = 10.0
    reprojection_weight_sigma_px: float = 5.0
    max_nfev: int = 800
    orientation_mode: Literal["correction_yaw", "off", "final_rotation"] = (
        "correction_yaw"
    )
    orientation_weight: float | None = None
    solver_method: Literal["whole", "window_then_whole", "whole_then_window"] = "whole"
    window_seconds: float = 2.0
    window_overlap_seconds: float = 0.5
    window_max_nfev: int = 200
    exclude_single_outlier_view: bool = False
    outlier_view_heading_window_frames: int | None = None
    outlier_view_heading_max_deg: float | None = None
    gvhmr_boundary_hold: Literal[False, "fixed_endpoint"] = False
    gvhmr_flip_refit_seed_deg: float | None = None
    gvhmr_flip_refit_grow_deg: float | None = None
    gvhmr_flip_refit_max_deg: float | None = None
    gvhmr_flip_refit_sigma_deg: float | None = None

    def __post_init__(self) -> None:
        self._validate_flip_refit()
        if not isinstance(self.exclude_single_outlier_view, bool):
            raise ValueError("placement.exclude_single_outlier_view must be a boolean")
        heading_window = self.outlier_view_heading_window_frames
        heading_max_deg = self.outlier_view_heading_max_deg
        if (heading_window is None) != (heading_max_deg is None):
            raise ValueError(
                "placement outlier-view heading settings must be set together"
            )
        if heading_window is not None and (
            isinstance(heading_window, bool)
            or not isinstance(heading_window, int)
            or heading_window < 1
        ):
            raise ValueError(
                "placement.outlier_view_heading_window_frames must be a positive integer"
            )
        if heading_max_deg is not None and (
            isinstance(heading_max_deg, bool)
            or not isinstance(heading_max_deg, (int, float))
            or not 0 <= heading_max_deg <= 180
        ):
            raise ValueError(
                "placement.outlier_view_heading_max_deg must be between 0 and 180"
            )
        if (
            self.gvhmr_boundary_hold is not False
            and self.gvhmr_boundary_hold != "fixed_endpoint"
        ):
            raise ValueError(
                "placement.gvhmr_boundary_hold must be false or fixed_endpoint"
            )
        if self.orientation_mode not in ("correction_yaw", "off", "final_rotation"):
            raise ValueError("Invalid placement.orientation_mode")
        if self.solver_method not in (
            "whole",
            "window_then_whole",
            "whole_then_window",
        ):
            raise ValueError("Invalid placement.solver_method")
        if self.orientation_mode == "off" and self.orientation_weight is not None:
            raise ValueError(
                "placement.orientation_mode=off requires orientation_weight=null"
            )
        for name in PLACEMENT_FLOAT_FIELDS:
            value = getattr(self, name)
            if name == "orientation_weight" and value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"placement.{name} must be finite and positive")
        for name in PLACEMENT_INT_FIELDS:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"placement.{name} must be a positive integer")
        if (
            not 3 <= self.min_joints <= 17
            or self.min_scale_pairs < 3
            or self.min_scale >= self.max_scale
        ):
            raise ValueError("Invalid placement support/scale bounds")
        overlap = self.window_overlap_seconds
        if (
            isinstance(overlap, bool)
            or not isinstance(overlap, (int, float))
            or not math.isfinite(overlap)
            or not 0 <= overlap < self.window_seconds
        ):
            raise ValueError(
                "placement.window_overlap_seconds must be finite and smaller than the window"
            )

    def _validate_flip_refit(self) -> None:
        settings = tuple(getattr(self, name) for name in GVHMR_FLIP_REFIT_FIELDS)
        if all(value is None for value in settings):
            return
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in settings
        ):
            raise ValueError("placement GVHMR flip refit requires four finite angles")
        seed, grow, maximum, sigma = settings
        if not (0 < seed <= 180 and 0 <= grow <= seed and 0 <= maximum <= 180):
            raise ValueError("placement GVHMR flip refit requires valid angle limits")
        sigma_rad = math.radians(sigma)
        if sigma_rad <= 0 or not math.isfinite(1 / sigma_rad):
            raise ValueError("placement GVHMR flip refit sigma must be positive")

    def recorded_settings(self) -> dict[str, Any]:
        settings = asdict(self)
        if self.gvhmr_flip_refit_seed_deg is None:
            for name in GVHMR_FLIP_REFIT_FIELDS:
                del settings[name]
        return settings

    @property
    def resolved_orientation_weight(self) -> float:
        if self.orientation_mode == "off":
            return 0.0
        return (
            self.temporal_weight
            if self.orientation_weight is None
            else self.orientation_weight
        )

    def window_frames(self, fps: float) -> tuple[int, int]:
        window = round(fps * self.window_seconds)
        overlap = round(fps * self.window_overlap_seconds)
        if window <= overlap:
            raise ValueError(
                "Placement window must exceed its overlap after conversion to native frames"
            )
        return window, overlap


class PlacementUnavailable(ValueError):
    def __init__(
        self,
        reason: PlacementRejection,
        message: str,
        *,
        diagnostics: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.diagnostics = diagnostics


@dataclass(frozen=True)
class TemporalPlacement:
    hip_position: FloatArray
    yaw_correction: FloatArray
    joints: FloatArray
    objective: float
    optimality: float
    nfev: int
    diagnostics: dict[str, Any]


def _validate(source: FloatArray, target: FloatArray, weights: FloatArray) -> None:
    if (
        source.ndim != 3
        or source.shape[1:] != (17, 3)
        or target.shape != source.shape
        or weights.shape != source.shape[:2]
    ):
        raise ValueError(
            "COCO17 placement expects matching (T,17,3) points and (T,17) weights"
        )
    if (
        not np.isfinite(source).all()
        or not np.isfinite(weights).all()
        or (weights < 0).any()
    ):
        raise ValueError("Source/weights must be finite and weights nonnegative")
    if not np.isfinite(target[weights > 0]).all():
        raise ValueError("Active target joints must be finite")


def _validate_rotation_shape(
    rotations: FloatArray | None,
    count: int,
    config: TemporalPlacementConfig,
) -> None:
    if rotations is None:
        if config.orientation_mode == "final_rotation":
            raise ValueError("final_rotation requires source body-to-court rotations")
    elif rotations.shape != (count, 3, 3):
        raise ValueError("Source body-to-court rotations must have shape (T,3,3)")


def _project_source_rotations(
    rotations: FloatArray | None,
    *,
    required: bool,
) -> FloatArray | None:
    if rotations is None:
        return None
    if np.isfinite(rotations).all() and (np.linalg.slogdet(rotations)[0] > 0).all():
        # PinholeCamera owns calibration validation. Its accepted matrix can be
        # slightly nonorthogonal, and composition rotates the Gram error.
        # The polar factor is the closest proper rotation for det > 0.
        try:
            left, _, right = np.linalg.svd(rotations)
        except np.linalg.LinAlgError:
            if required:
                raise
        else:
            return left @ right
    elif required:
        raise ValueError("final_rotation requires finite right-handed source matrices")
    return None


def initial_placement(
    source: FloatArray,
    target: FloatArray,
    weights: FloatArray,
    config: TemporalPlacementConfig,
) -> tuple[FloatArray, FloatArray, NDArray[np.uint8]]:
    """Weighted horizontal Procrustes; never interpolate invalid frame estimates."""
    _validate(source, target, weights)
    count = len(source)
    yaw = np.zeros(count)
    root = np.zeros((count, 3))
    reasons: NDArray[np.uint8] = np.full(
        count, int(PlacementRejection.INSUFFICIENT_JOINTS), np.uint8
    )
    for t in np.flatnonzero((weights > 0).sum(-1) >= config.min_joints):
        good = weights[t] > 0
        x, y, w = source[t, good], target[t, good], weights[t, good]
        mx, my = np.average(x, axis=0, weights=w), np.average(y, axis=0, weights=w)
        dx, dy = x - mx, y - my
        a = float(np.sum(w * (dx[:, 0] * dy[:, 0] + dx[:, 1] * dy[:, 1])))
        b = float(np.sum(w * (dx[:, 0] * dy[:, 1] - dx[:, 1] * dy[:, 0])))
        if np.hypot(a, b) / w.sum() < 1e-6:
            reasons[t] = int(PlacementRejection.UNOBSERVABLE_YAW)
            continue
        yaw[t] = np.arctan2(b, a)
        c, s = np.cos(yaw[t]), np.sin(yaw[t])
        root[t] = my - [c * mx[0] - s * mx[1], s * mx[0] + c * mx[1], mx[2]]
        reasons[t] = 0
    return yaw, root, reasons


def estimate_body_scale(
    source: FloatArray,
    target: FloatArray,
    weights: FloatArray,
    config: TemporalPlacementConfig,
) -> tuple[float, int]:
    """One median paired-bone ratio for every accepted segment of one identity."""
    _validate(source, target, weights)
    ratios: list[float] = []
    for a, b in BODY_EDGES:
        active = (weights[:, a] > 0) & (weights[:, b] > 0)
        src = np.linalg.norm(source[:, a] - source[:, b], axis=-1)
        dst = np.linalg.norm(target[:, a] - target[:, b], axis=-1)
        active &= (src > 0.1) & np.isfinite(dst) & (dst > 0.1)
        ratios.extend((dst[active] / src[active]).tolist())
    if len(ratios) < config.min_scale_pairs:
        raise PlacementUnavailable(
            PlacementRejection.INSUFFICIENT_SCALE,
            "Not enough paired bones for a person-level scale",
        )
    scale = float(np.median(ratios))
    if not config.min_scale <= scale <= config.max_scale:
        raise PlacementUnavailable(
            PlacementRejection.SCALE_OUT_OF_RANGE,
            f"Body scale {scale:.6g} is outside configured bounds",
        )
    return scale, len(ratios)


def fit_temporal_placement(
    source: FloatArray,
    target: FloatArray,
    weights: FloatArray,
    *,
    scale: float,
    fps: float,
    config: TemporalPlacementConfig,
    source_rotations: FloatArray | None = None,
) -> TemporalPlacement:
    """Fit one contiguous supported interval; source is court-oriented, hip-centered.

    Source rotations map the posed body to court coordinates before yaw correction.
    The caller supplies one contiguous interval within a single body segment.
    """
    _validate(source, target, weights)
    if (
        not len(source)
        or not math.isfinite(fps)
        or fps <= 0
        or not math.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError(
            "Nonempty placement and positive finite fps/scale are required"
        )
    _validate_rotation_shape(source_rotations, len(source), config)
    rotation_for_objective = _project_source_rotations(
        source_rotations,
        required=config.orientation_mode == "final_rotation",
    )
    if config.solver_method != "whole":
        config.window_frames(fps)
    scaled = source * scale
    yaw, root, reasons = initial_placement(scaled, target, weights, config)
    if reasons.any():
        raise PlacementUnavailable(
            PlacementRejection(int(reasons[reasons != 0][0])),
            "Unsupported frames must split the placement interval",
        )
    yaw = np.asarray(np.unwrap(yaw), np.float64)
    objective = PlacementObjective(
        scaled, target, weights, fps, config, source_rotations=rotation_for_objective
    )
    initial = np.column_stack((yaw, root)).ravel()
    result, diagnostics = solve_placement(objective, scaled, target, weights, initial)
    final = diagnostics["attempts"][-1]["final_solve"]
    if result is None:
        raise PlacementUnavailable(
            PlacementRejection.SOLVER_FAILED,
            f"Temporal placement failed: {final['message']}",
            diagnostics=diagnostics,
        )
    parameters = result.reshape(-1, 4)
    angle, root = parameters[:, 0], parameters[:, 1:]
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    joints = (
        np.stack(
            (
                c * scaled[..., 0] - s * scaled[..., 1],
                s * scaled[..., 0] + c * scaled[..., 1],
                scaled[..., 2],
            ),
            -1,
        )
        + root[:, None]
    )
    return TemporalPlacement(
        root,
        angle,
        joints,
        final["final_cost"],
        final["optimality"],
        final["nfev"],
        diagnostics,
    )


def fit_held_boundary(
    source: FloatArray,
    target: FloatArray,
    weights: FloatArray,
    *,
    scale: float,
    fps: float,
    config: TemporalPlacementConfig,
    source_rotation: FloatArray,
    endpoint_hip: FloatArray,
    endpoint_yaw: float,
) -> tuple[FloatArray, FloatArray]:
    """Place one observed frame with fixed scale and a stationary endpoint prior.

    Only the held row contributes data. Repeating the fixed endpoint in the
    second difference penalizes a one-frame change using the native-fps
    acceleration factors and the same pseudo-Huber data term as the track fit.
    """
    if len(source) != 1:
        raise ValueError("A boundary hold places one frame at a time")
    scaled = source * scale
    _, _, reasons = initial_placement(scaled, target, weights, config)
    if reasons[0]:
        raise PlacementUnavailable(
            PlacementRejection(int(reasons[0])),
            "Boundary frame cannot determine a placement",
        )

    source_triplet = np.repeat(scaled, 3, axis=0)
    target_triplet = np.repeat(target, 3, axis=0)
    triplet_weights = np.pad(weights, ((2, 0), (0, 0)))
    rotations = (
        _project_source_rotations(np.repeat(source_rotation, 3, axis=0), required=True)
        if config.orientation_mode == "final_rotation"
        else None
    )
    objective = PlacementObjective(
        source_triplet, target_triplet, triplet_weights, fps, config,
        source_rotations=rotations,
    )
    parameters, diagnostics = solve_fixed_endpoint(
        objective, source_triplet, target_triplet, triplet_weights,
        np.r_[endpoint_yaw, endpoint_hip],
    )
    if parameters is None:
        raise PlacementUnavailable(
            PlacementRejection.SOLVER_FAILED,
            f"Boundary placement failed: {diagnostics['message']}",
            diagnostics=diagnostics,
        )
    return parameters[None, 1:], parameters[:1]


@dataclass(frozen=True)
class PlacedTrack:
    hip_position: FloatArray
    yaw_correction: FloatArray
    valid: NDArray[np.bool_]
    reasons: NDArray[np.uint8]
    scale: float | None
    scale_pairs: int
    intervals: list[dict[str, Any]]


def fit_supported_track(
    source: FloatArray,
    target: FloatArray,
    weights: FloatArray,
    segment_ids: NDArray[np.int64],
    *,
    fps: float,
    config: TemporalPlacementConfig,
    source_rotations: FloatArray | None = None,
) -> PlacedTrack:
    """Fit one person at native fps, with one scale and no temporal gap bridges."""
    _validate(source, target, weights)
    _validate_rotation_shape(source_rotations, len(source), config)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Placement fps must be finite and positive")
    if segment_ids.shape != (len(source),) or not np.issubdtype(
        segment_ids.dtype, np.integer
    ):
        raise ValueError("Body segment IDs must match the time axis")
    active_weights = np.where(segment_ids[:, None] >= 0, weights, 0)
    _, _, reasons = initial_placement(source, target, active_weights, config)
    good = reasons == 0
    reasons[segment_ids < 0] = 1  # no recovered body; retains the existing v2 code
    position, yaw = np.zeros((len(source), 3)), np.zeros(len(source))
    intervals: list[dict[str, Any]] = []
    try:
        scale, pairs = estimate_body_scale(
            source, target, np.where(good[:, None], active_weights, 0), config
        )
    except PlacementUnavailable as exc:
        reasons[good] = int(exc.reason)
        intervals.append(
            {"status": "rejected", "reason": exc.reason.name, "message": str(exc)}
        )
        return PlacedTrack(
            position, yaw, np.zeros(len(source), bool), reasons, None, 0, intervals
        )
    indices = np.flatnonzero(good)
    boundaries = (
        np.flatnonzero((np.diff(indices) != 1) | (np.diff(segment_ids[indices]) != 0))
        + 1
    )
    for frames in np.split(indices, boundaries):
        if not len(frames):
            continue
        info: dict[str, Any] = {
            "start_frame": int(frames[0]),
            "end_frame": int(frames[-1]) + 1,
            "body_segment": int(segment_ids[frames[0]]),
        }
        try:
            fit = fit_temporal_placement(
                source[frames],
                target[frames],
                active_weights[frames],
                scale=scale,
                fps=fps,
                config=config,
                source_rotations=None
                if source_rotations is None
                else source_rotations[frames],
            )
        except PlacementUnavailable as exc:
            reasons[frames] = int(exc.reason)
            info.update(status="rejected", reason=exc.reason.name, message=str(exc))
            if exc.diagnostics is not None:
                info["solver"] = exc.diagnostics
        else:
            position[frames], yaw[frames] = fit.hip_position, fit.yaw_correction
            info.update(
                status="ok",
                nfev=fit.nfev,
                objective=fit.objective,
                optimality=fit.optimality,
                solver=fit.diagnostics,
            )
        intervals.append(info)
    return PlacedTrack(position, yaw, reasons == 0, reasons, scale, pairs, intervals)
