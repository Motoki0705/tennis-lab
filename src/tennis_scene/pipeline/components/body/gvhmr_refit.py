"""Select near-reversals on a frozen placement and fit only their local variables."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.motion_alignment.mesh_placement import CanonicalBody
from src.tennis_scene.motion_alignment.temporal import (
    TemporalPlacementConfig,
    _project_source_rotations,
)
from src.tennis_scene.motion_alignment.temporal_objective import (
    FloatArray,
    PlacementObjective,
    principal_yaw,
)
from src.tennis_scene.motion_alignment.temporal_solver import solve_fixed_window

_SOURCE_CONTEXT_FRAMES = 8
_SOURCE_PATH_LIMIT_DEG = 90.0


@dataclass(frozen=True)
class FlipRefitWindow:
    start: int
    stop: int
    source_context: tuple[int, int]
    source_path_deg: float | None

    @property
    def exclusion_reason(self) -> str | None:
        if self.source_path_deg is None:
            return "source_heading_unavailable"
        if self.source_path_deg >= _SOURCE_PATH_LIMIT_DEG:
            return "source_rotation"
        return None


def _extend(
    available: NDArray[np.bool_], start: int, stop: int, context: int
) -> tuple[int, int]:
    low, high = start, stop
    while low > max(0, start - context) and available[low - 1]:
        low -= 1
    while high < min(len(available), stop + context) and available[high]:
        high += 1
    return low, high


def flip_refit_windows(
    mesh: NDArray[np.bool_],
    segments: NDArray[np.int64],
    yaw_correction: FloatArray,
    rotations: FloatArray,
    config: TemporalPlacementConfig,
) -> Iterator[FlipRefitWindow]:
    seed = config.gvhmr_flip_refit_seed_deg
    grow = config.gvhmr_flip_refit_grow_deg
    if seed is None or grow is None:
        return
    distance = np.abs(principal_yaw(yaw_correction))
    rows = np.flatnonzero(mesh & (segments >= 0) & (distance >= math.radians(grow)))
    breaks = np.flatnonzero((np.diff(rows) != 1) | (np.diff(segments[rows]) != 0)) + 1
    front = rotations[:, :2, 2]
    heading = np.arctan2(front[:, 1], front[:, 0])
    heading_valid = np.linalg.norm(front, axis=-1) >= 0.10
    for active in np.split(rows, breaks):
        if not len(active) or not (distance[active] >= math.radians(seed)).any():
            continue
        start, stop = int(active[0]), int(active[-1]) + 1
        support = mesh & (segments == segments[start]) & heading_valid
        low, high = _extend(support, start, stop, _SOURCE_CONTEXT_FRAMES)
        path = (
            float(np.rad2deg(np.abs(principal_yaw(np.diff(heading[low:high]))).sum()))
            if support[active].all()
            else None
        )
        yield FlipRefitWindow(start, stop, (low, high), path)


def fit_flip_window(
    start: int,
    stop: int,
    canonical: CanonicalBody,
    target: FloatArray,
    weights: FloatArray,
    previous: FloatArray,
    previous_root: NDArray[np.float32],
    anchor_available: NDArray[np.bool_],
    *,
    scale: float,
    fps: float,
    config: TemporalPlacementConfig,
) -> tuple[FloatArray | None, dict[str, Any]]:
    """Keep the original endpoint transforms and initialize each active SMPL root."""
    yaw_max, sigma = config.gvhmr_flip_refit_max_deg, config.gvhmr_flip_refit_sigma_deg
    assert yaw_max is not None and sigma is not None
    low, high = _extend(anchor_available, start, stop, 2)
    left, right = start - low, stop - low
    state = previous[low:high].copy()
    # For the linear correction-yaw acceleration, choose the circular branch of
    # each fixed halo nearest the zero-yaw initialization. Keep its internal
    # differences and its physical transforms fixed.
    for halo in (state[:left, 0][::-1], state[right:, 0]):
        if len(halo):
            halo -= halo[0] - principal_yaw(halo[:1])[0]
    state[left:right, 0] = 0
    state[left:right, 1:] = (
        previous_root[start:stop] - scale * canonical.root_from_hip[start:stop]
    )
    local_source = canonical.joints[low:high] * scale
    local_target = target[low:high]
    local_weights = weights[low:high].copy()
    local_weights[:left] = 0
    local_weights[right:] = 0
    source_rotations = (
        _project_source_rotations(canonical.rotation[low:high], required=True)
        if config.orientation_mode == "final_rotation"
        else None
    )
    objective = PlacementObjective(
        local_source,
        local_target,
        local_weights,
        fps,
        config,
        source_rotations=source_rotations,
        yaw_excess=(math.radians(yaw_max), math.radians(sigma)),
    )
    parameters, diagnostics = solve_fixed_window(
        objective, local_source, local_target, local_weights, state, left, right
    )
    return parameters, {
        **diagnostics,
        "fixed_frames": [*range(low, start), *range(stop, high)],
    }
