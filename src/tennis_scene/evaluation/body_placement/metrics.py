"""Coverage and reprojection diagnostics on a common player-frame cohort."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.motion_alignment.temporal import (
    PlacementRejection,
    TemporalPlacementConfig,
)
from src.tennis_scene.pipeline.components.player_reconstruction import (
    ReconstructedPlayers,
    placement_weights,
)
from src.tennis_scene.pipeline.observation_types import GroupedObservations
from src.utils.geometry.triangulation import PinholeCamera, PointRejection

from .replay import PlacementClip


@dataclass(frozen=True)
class InputSupport:
    observed: NDArray[np.bool_]  # (P,T), any original row for this selected ID
    representative_observed: NDArray[np.bool_]
    body_segment: NDArray[np.int64]  # -1 outside every recovered segment
    source_view: NDArray[np.int64]  # (P,), in the clip's camera order
    weights: NDArray[np.float64]  # (P,T,17), with or without a body input
    min_joints: int

    @property
    def body_available(self) -> NDArray[np.bool_]:
        return self.body_segment >= 0

    @property
    def sufficient_joints(self) -> NDArray[np.bool_]:
        return (self.weights > 0).sum(axis=-1) >= self.min_joints


def input_support(clip: PlacementClip, config: TemporalPlacementConfig) -> InputSupport:
    people = clip.people
    resolved = clip.resolved_config(config)
    count, _, frames = people.source_rows.shape
    segment = np.full((count, frames), -1, np.int64)
    representative = np.empty((count, frames), bool)
    views = np.empty(count, np.int64)
    weights = np.empty((count, frames, 17), np.float64)
    for p, body in enumerate(clip.recovered.bodies):
        view = clip.source.camera_ids.index(body.camera_id)
        views[p] = view
        representative[p] = people.source_rows[p, view] >= 0
        for index, sample in enumerate(body.segments):
            segment[p, sample.source_frames[0] : sample.source_frames[-1] + 1] = index
        weights[p] = placement_weights(people.skeleton, people.grouped, p, resolved)
    return InputSupport(
        (people.source_rows >= 0).any(axis=1),
        representative,
        segment,
        views,
        weights,
        resolved.min_joints,
    )


# Stage order is also the explicit tie-break for timestamps with multiple players
# failing for different reasons. Each player has its own first failure.
FAILURE_ORDER = (
    "no_id_observation",
    "no_body_camera_unobserved",
    "no_body_sampling_or_selection",
    "insufficient_joints",
    "unobservable_yaw",
    "insufficient_scale",
    "scale_out_of_range",
    "solver_failed",
    "excessive_root_speed",
    "heading_degenerate",
    "mesh_reprojection",
)

_ROOT_REASONS: dict[str, int] = {
    **{reason.name.lower(): int(reason) for reason in PlacementRejection},
    "excessive_root_speed": int(PointRejection.EXCESSIVE_SPEED),
}


def first_missing(
    placed: ReconstructedPlayers,
    support: InputSupport,
) -> dict[str, NDArray[np.bool_]]:
    """Assign each missing mesh to one first failure on that player's timeline."""
    absent = ~placed.smpl_valid
    observed = support.observed
    has_body = support.body_available
    upstream = observed & has_body & absent
    if (
        np.any(placed.root_valid & (~observed | ~has_body))
        or np.any(placed.heading_valid & ~placed.root_valid)
        or np.any(placed.smpl_valid & ~placed.heading_valid)
    ):
        raise ValueError("Saved validity and placement prerequisites disagree")
    missing = {
        "no_id_observation": absent & ~observed,
        "no_body_camera_unobserved": absent
        & observed
        & ~has_body
        & ~support.representative_observed,
        "no_body_sampling_or_selection": absent
        & observed
        & ~has_body
        & support.representative_observed,
        **{
            name: upstream & ~placed.root_valid & (placed.root_reasons == code)
            for name, code in _ROOT_REASONS.items()
        },
        "heading_degenerate": upstream & placed.root_valid & ~placed.heading_valid,
        "mesh_reprojection": upstream & placed.heading_valid,
    }
    if not np.array_equal(np.stack(tuple(missing.values())).sum(axis=0), absent):
        uncovered = absent & ~np.logical_or.reduce(tuple(missing.values()))
        raise ValueError(
            f"Missing mesh without a known first failure. Root codes: {np.unique(placed.root_reasons[uncovered])}"
        )
    return {name: missing[name] for name in FAILURE_ORDER}


def distribution(values: NDArray[Any]) -> dict[str, int | float | None]:
    values = np.asarray(values).ravel()
    if not np.isfinite(values).all():
        raise ValueError("Distribution samples must be finite")
    return {
        "count": int(values.size),
        "median": float(np.median(values)) if values.size else None,
        "p95": float(np.quantile(values, 0.95)) if values.size else None,
        "max": float(values.max()) if values.size else None,
    }


def run_lengths(mask: NDArray[np.bool_]) -> NDArray[np.int64]:
    """Consecutive true lengths on each row, with no bridges across rows/clips."""
    runs: list[NDArray[np.int64]] = []
    for row in np.atleast_2d(mask):
        edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
        runs.append(np.asarray(edges[1::2] - edges[::2], dtype=np.int64))
    return np.concatenate(runs) if runs else np.empty(0, np.int64)


def missing_counts(first_failure: dict[str, NDArray[np.bool_]]) -> dict[str, Any]:
    remaining = np.ones(next(iter(first_failure.values())).shape[1], bool)
    counts: dict[str, Any] = {}
    for name in FAILURE_ORDER:
        mask = first_failure[name]
        any_player = mask.any(axis=0)
        counts[name] = {
            "player_frames": int(mask.sum()),
            "times_any_player": int(any_player.sum()),
            "times_exclusive": int((remaining & any_player).sum()),
            "player_missing_run_frames": distribution(run_lengths(mask)),
            "time_missing_run_frames": distribution(run_lengths(any_player)),
        }
        remaining &= ~any_player
    return {
        "reason_priority": list(FAILURE_ORDER),
        "by_reason": counts,
        "times_any_missing": int((~remaining).sum()),
        "times_multiple_reasons": int(
            (np.stack(tuple(first_failure.values())).any(axis=1).sum(axis=0) > 1).sum()
        ),
    }


def coverage(
    placed: ReconstructedPlayers,
    support: InputSupport,
    *,
    baseline: ReconstructedPlayers | None = None,
) -> dict[str, Any]:
    """Report all-player completeness and paired recovery on fixed input support."""
    common = (support.body_available & support.sufficient_joints).all(axis=0)
    current = (placed.root_valid, placed.heading_valid, placed.smpl_valid)
    previous = (
        (baseline.root_valid, baseline.heading_valid, baseline.smpl_valid)
        if baseline is not None
        else current
    )
    report: dict[str, Any] = {}
    for name, seen, base in zip(
        ("root", "heading", "mesh"), current, previous, strict=True
    ):
        times = seen.all(axis=0)
        before = base.all(axis=0)
        report[name] = {
            "all_player_frames": int(seen.size),
            "valid_player_frames": int(seen.sum()),
            "all_times": int(times.size),
            "all_players_valid_times": int(times.sum()),
            "common_support_times": int(common.sum()),
            "all_players_valid_on_common_support_times": int((times & common).sum()),
            "recovered_player_frames": int((seen & ~base).sum()),
            "newly_missing_player_frames": int((~seen & base).sum()),
            "recovered_all_players_times": int((times & ~before).sum()),
            "newly_missing_all_players_times": int((~times & before).sum()),
            "missing_player_run_frames": distribution(run_lengths(~seen)),
            "any_player_missing_run_frames": distribution(run_lengths(~times)),
        }
    speed = placed.root_reasons == PointRejection.EXCESSIVE_SPEED
    if baseline is not None:
        speed &= baseline.root_reasons != PointRejection.EXCESSIVE_SPEED
    return {
        "validity": report,
        "excessive_root_speed_player_frames": int(speed.sum()),
        "excessive_root_speed_times": int(speed.any(axis=0).sum()),
        "compared_to_baseline": baseline is not None,
    }


def excluded_reprojection(
    joints_court_m: NDArray[np.float64],
    valid: NDArray[np.bool_],
    grouped: GroupedObservations,
    cameras: tuple[PinholeCamera, ...],
    triangulation_inliers: NDArray[np.bool_],
    support: InputSupport,
    *,
    fit_2d: NDArray[np.bool_] | None = None,
) -> dict[str, Any]:
    """Score measured observations outside placement support and the source view.

    Tracking, calibration and upstream view selection still belong to the same
    four-view run. These are excluded-view residuals, with no full LOVO claim.
    A 2D-fitting condition must supply the observations it consumed.
    """
    if fit_2d is not None and fit_2d.shape != triangulation_inliers.shape:
        raise ValueError("2D fit mask must follow the player/view/frame/joint order")
    if not np.isfinite(joints_court_m[valid]).all():
        raise ValueError("Valid projection joints must be finite")
    projections = np.where(valid[..., None, None], joints_court_m, 0.0)
    used_3d = triangulation_inliers & (support.weights > 0)[:, None]
    used_by_fit = used_3d if fit_2d is None else used_3d | fit_2d
    reports: dict[str, dict[str, Any]] = {}
    for view, camera in enumerate(cameras):
        uv, front = camera.project(projections)
        available = (
            valid[..., None]
            & grouped.visibility[:, view]
            & (support.source_view != view)[:, None, None]
            & (support.weights > 0)
        )
        joint_excluded = available & ~used_by_fit[:, view]
        frame_excluded = joint_excluded & ~used_by_fit[:, view].any(
            axis=-1, keepdims=True
        )
        reports[camera.camera_id] = {}
        for name, mask in (
            ("joint_excluded", joint_excluded),
            ("frame_excluded", frame_excluded),
        ):
            accepted = mask & front
            distance = np.linalg.norm(
                uv[accepted] - grouped.uv_px[:, view][accepted], axis=-1
            )
            reports[camera.camera_id][name] = {
                "eligible_points": int(mask.sum()),
                "behind_camera": int((mask & ~front).sum()),
                "residual_px": distribution(distance),
            }
    return {"view_scope": "fixed_tracking_and_calibration", "per_camera": reports}


def solver_effort(placed: ReconstructedPlayers) -> dict[str, Any]:
    """Sum all recorded solver work and report legacy interval counts separately."""
    intervals = [
        interval
        for player in placed.diagnostics["players"].values()
        for interval in player["intervals"]
        if "start_frame" in interval
    ]
    counts = {
        "intervals": len(intervals),
        "converged_intervals": sum(row["status"] == "ok" for row in intervals),
    }
    work_totals: dict[str, int | float] = {}
    legacy = []
    for interval in intervals:
        work = interval.get("solver", {}).get("work")
        if work is None:
            legacy.append(interval)
            continue
        if not isinstance(work, Mapping):
            raise ValueError("Solver work must be a mapping of named counters")
        for name, value in work.items():
            if type(value) in (int, float):
                work_totals[name] = work_totals.get(name, 0) + value
    return {
        **counts,
        "convergence_rate": counts["converged_intervals"] / len(intervals)
        if intervals
        else None,
        "work": {
            "intervals_recorded": len(intervals) - len(legacy),
            "intervals_missing": len(legacy),
            "totals": work_totals,
        },
        "evaluations": {
            key: {
                "intervals_recorded": sum(row.get(key) is not None for row in legacy),
                "sum_recorded": sum(
                    row[key] for row in legacy if row.get(key) is not None
                ),
            }
            for key in ("nfev", "njev")
        },
    }
