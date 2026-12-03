"""Paired player-motion scores on the fixed geometric reference and native frames."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.player_motion_refinement.heading import (
    continuous_runs,
    runs,
    wrap,
)

BOOTSTRAP_SEED = 2855
REPLICATES = 10_000
SEVERE_HEADING_DEG = 135
DECISION_RULE = "meiji_player_gap_heading_v1"

# Positive deltas improve coverage and amplitude. The remaining metrics are losses.
MAX_LOSS = {
    "mesh_coverage_pct": 0.0,
    "missing_episodes": 0.0,
    "severe_135_frames": 0.0,
    "heading_p95_deg": 1.0,
    "heading_median_deg": 0.5,
    "fixed_point_p95_px": 1.0,
    "turn_abs_peak_p95_frames": 1.0,
    "turn_amplitude_p10": 0.10,
    "new_missing_turns": 0.0,
    "new_reversed_turns": 0.0,
    "new_missing_fixed_points": 0.0,
}
HIGHER_IS_BETTER = frozenset({"mesh_coverage_pct", "turn_amplitude_p10"})
PRIMARY = {
    "disappearance": ("mesh_coverage_pct", "missing_episodes"),
    "heading": ("severe_135_frames", "heading_p95_deg"),
}
COUNT_METRICS = (
    "missing_episodes",
    "severe_135_frames",
    "new_missing_turns",
    "new_reversed_turns",
    "new_missing_fixed_points",
)


@dataclass(frozen=True)
class HeadingReference:
    keys: NDArray[np.void]
    reference_heading_rad: NDArray[np.float64]
    heading_score_mask: NDArray[np.bool_]
    continuous_pairs: NDArray[np.bool_]


@dataclass(frozen=True)
class ClipPrediction:
    keys: NDArray[np.void]
    mesh_valid: NDArray[np.bool_]
    heading_rad: NDArray[np.float64]
    fixed_residual_px: NDArray[np.float64]


@dataclass(frozen=True)
class ReferenceTurn:
    player: int
    start: int
    stop: int
    displacement: float
    peak_s: float
    stride: int


def _smooth(angle: NDArray[np.float64]) -> NDArray[np.float64]:
    padded = np.pad(np.unwrap(angle), 2, mode="edge")
    return np.asarray(
        np.median(np.lib.stride_tricks.sliding_window_view(padded, 5), axis=1)
    )


def _peak_time(
    angle: NDArray[np.float64],
    time_s: NDArray[np.float64],
    direction: float,
    stride: int,
) -> float:
    speed = (
        direction
        * (angle[stride:] - angle[:-stride])
        / (time_s[stride:] - time_s[:-stride])
    )
    peak = int(np.argmax(speed))
    return float((time_s[peak] + time_s[peak + stride]) / 2)


def _strong_turns(
    reference: HeadingReference, time_s: NDArray[np.float64], fps: float
) -> list[ReferenceTurn]:
    """Select the non-overlapping strong geometric turn windows from #2743."""
    steps, stride = round(0.30 * fps), max(1, round(0.05 * fps))
    selected: list[ReferenceTurn] = []
    for player, row in enumerate(reference.heading_score_mask):
        candidates: list[ReferenceTurn] = []
        for start, stop in continuous_runs(row, reference.continuous_pairs[player]):
            raw = reference.reference_heading_rad[player, start:stop]
            if len(raw) <= steps or steps < stride:
                continue
            trajectory = _smooth(raw)
            for offset in range(len(raw) - steps):
                part = slice(offset, offset + steps + 1)
                window = trajectory[part]
                displacement = float(window[-1] - window[0])
                if (
                    abs(displacement) < np.deg2rad(45)
                    or abs(displacement) < 0.8 * np.abs(np.diff(window)).sum()
                    or np.abs(wrap(np.diff(raw[part]))).max() > np.deg2rad(25)
                ):
                    continue
                first, end = start + offset, start + offset + steps + 1
                peak = _peak_time(
                    window, time_s[first:end], np.sign(displacement), stride
                )
                candidates.append(
                    ReferenceTurn(player, first, end, displacement, peak, stride)
                )
        occupied: NDArray[np.bool_] = np.zeros(len(time_s), bool)
        for turn in sorted(candidates, key=lambda t: (-abs(t.displacement), t.start)):
            if not occupied[turn.start : turn.stop].any():
                occupied[turn.start : turn.stop] = True
                selected.append(turn)
    return selected


def _follow_turns(
    heading: NDArray[np.float64],
    time_s: NDArray[np.float64],
    turns: list[ReferenceTurn],
) -> NDArray[np.float64]:
    values = np.full((len(turns), 2), np.nan)
    for i, turn in enumerate(turns):
        observed = heading[turn.player, turn.start : turn.stop]
        if np.isfinite(observed).all():
            trajectory = _smooth(observed)
            peak = _peak_time(
                trajectory,
                time_s[turn.start : turn.stop],
                np.sign(turn.displacement),
                turn.stride,
            )
            values[i] = (
                abs(peak - turn.peak_s),
                (trajectory[-1] - trajectory[0]) / turn.displacement,
            )
    return values


def _percentile(values: NDArray[np.float64], q: int) -> float | None:
    return float(np.percentile(values, q)) if values.size else None


Values = dict[str, int | float | None]


@dataclass(frozen=True)
class ClipScores:
    clip_id: str
    player_frames: int
    baseline: Values
    candidate: Values
    heading_errors_deg: tuple[NDArray[np.float64], NDArray[np.float64]]
    turn_amplitudes: tuple[NDArray[np.float64], NDArray[np.float64]]
    support: dict[str, int]

    def report(self) -> dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "player_frames": self.player_frames,
            "support": self.support,
            "baseline": self.baseline,
            "candidate": self.candidate,
        }


def _clip_values(
    mesh: NDArray[np.bool_],
    errors: NDArray[np.float64],
    common_residual: NDArray[np.float64],
    common_turns: NDArray[np.float64],
    fps: float,
) -> Values:
    frames = int(mesh.sum())
    return {
        "mesh_frames": frames,
        "mesh_coverage_pct": 100 * frames / mesh.size,
        "missing_episodes": sum(1 for row in mesh for _ in runs(~row)),
        "severe_135_frames": int((errors >= SEVERE_HEADING_DEG).sum()),
        "heading_median_deg": _percentile(errors, 50),
        "heading_p95_deg": _percentile(errors, 95),
        "fixed_point_p95_px": _percentile(common_residual, 95),
        "turn_abs_peak_p95_frames": _percentile(common_turns[:, 0] * fps, 95),
        "turn_amplitude_p10": _percentile(common_turns[:, 1], 10),
        "new_missing_turns": 0,
        "new_reversed_turns": 0,
        "new_missing_fixed_points": 0,
    }


def score_clip(
    clip_id: str,
    fps: float,
    reference: HeadingReference,
    baseline: ClipPrediction,
    candidate: ClipPrediction,
) -> ClipScores:
    """Score paired outputs on the same raw ID, frame, time and segment keys."""
    mask, angles = reference.heading_score_mask, reference.reference_heading_rad
    if (
        mask.ndim != 2
        or not mask.size
        or mask.shape != angles.shape
        or mask.shape != reference.keys.shape
        or mask.dtype != np.bool_
        or reference.continuous_pairs.shape != (mask.shape[0], mask.shape[1] - 1)
        or reference.continuous_pairs.dtype != np.bool_
        or not np.isfinite(angles[mask]).all()
        or not np.isfinite(fps)
        or fps <= 0
    ):
        raise ValueError(f"Invalid heading reference: {clip_id}")
    for prediction in (baseline, candidate):
        if (
            not np.array_equal(prediction.keys, reference.keys)
            or prediction.heading_rad.shape != mask.shape
            or prediction.mesh_valid.shape != mask.shape
            or prediction.mesh_valid.dtype != np.bool_
            or prediction.fixed_residual_px.shape[:2] != mask.shape
            or prediction.fixed_residual_px.shape != baseline.fixed_residual_px.shape
        ):
            raise ValueError(
                f"Replay and reference row keys or scoring axes differ: {clip_id}"
            )

    base_head = np.where(baseline.mesh_valid, baseline.heading_rad, np.nan)
    cand_head = np.where(candidate.mesh_valid, candidate.heading_rad, np.nan)
    base_heading, cand_heading = np.isfinite(base_head), np.isfinite(cand_head)
    common_head = mask & base_heading & cand_heading
    base_error = np.abs(np.rad2deg(wrap(base_head[common_head] - angles[common_head])))
    cand_error = np.abs(np.rad2deg(wrap(cand_head[common_head] - angles[common_head])))

    base_px, cand_px = baseline.fixed_residual_px, candidate.fixed_residual_px
    base_points, cand_points = np.isfinite(base_px), np.isfinite(cand_px)
    common_points = base_points & cand_points
    time_s = reference.keys["time_s"][0]
    turns = _strong_turns(reference, time_s, fps)
    base_turns = _follow_turns(base_head, time_s, turns)
    cand_turns = _follow_turns(cand_head, time_s, turns)
    base_available = np.isfinite(base_turns[:, 1])
    cand_available = np.isfinite(cand_turns[:, 1])
    common_turns = base_available & cand_available
    left = _clip_values(
        baseline.mesh_valid,
        base_error,
        base_px[common_points],
        base_turns[common_turns],
        fps,
    )
    right = _clip_values(
        candidate.mesh_valid,
        cand_error,
        cand_px[common_points],
        cand_turns[common_turns],
        fps,
    )
    right.update(
        {
            "new_missing_turns": int((base_available & ~cand_available).sum()),
            "new_reversed_turns": int(
                (common_turns & (base_turns[:, 1] >= 0) & (cand_turns[:, 1] < 0)).sum()
            ),
            "new_missing_fixed_points": int((base_points & ~cand_points).sum()),
        }
    )
    return ClipScores(
        clip_id,
        mask.size,
        left,
        right,
        (base_error, cand_error),
        (base_turns[common_turns, 1], cand_turns[common_turns, 1]),
        {
            "heading_eligible": int(mask.sum()),
            "heading_common": int(common_head.sum()),
            "heading_baseline_available": int((mask & base_heading).sum()),
            "heading_candidate_available": int((mask & cand_heading).sum()),
            "fixed_points_common": int(common_points.sum()),
            "turn_windows": len(turns),
            "turn_paired_events": int(common_turns.sum()),
        },
    )


def _draw(count: int) -> NDArray[np.int64]:
    return np.random.default_rng(BOOTSTRAP_SEED).integers(0, count, (REPLICATES, count))


def _bounds(values: NDArray[np.float64]) -> tuple[float, float]:
    bounds = np.asarray(np.percentile(values, [2.5, 97.5]))
    return float(bounds[0]), float(bounds[1])


@dataclass(frozen=True)
class PairedStatistic:
    baseline: float
    candidate: float
    delta: float
    delta_ci95: tuple[float, float]
    baseline_ci95: tuple[float, float]
    candidate_ci95: tuple[float, float]
    clips: int


def _statistic(
    base: float,
    cand: float,
    delta: float,
    base_draws: NDArray[np.float64],
    cand_draws: NDArray[np.float64],
    delta_draws: NDArray[np.float64],
    clips: int,
) -> PairedStatistic:
    return PairedStatistic(
        float(base),
        float(cand),
        float(delta),
        _bounds(delta_draws),
        _bounds(base_draws),
        _bounds(cand_draws),
        clips,
    )


def _clip_statistic(
    clips: list[ClipScores], metric: str, draw: NDArray[np.int64]
) -> PairedStatistic | None:
    base = np.array([row.baseline[metric] for row in clips], np.float64)
    cand = np.array([row.candidate[metric] for row in clips], np.float64)
    common = np.isfinite(base) & np.isfinite(cand)
    count = int(common.sum())
    if not count:
        return None
    sample = draw if count == len(clips) else _draw(count)
    base, cand = base[common], cand[common]
    delta = cand - base
    reduce = np.sum if metric in COUNT_METRICS else np.mean
    return _statistic(
        float(reduce(base)),
        float(reduce(cand)),
        float(reduce(delta)),
        reduce(base[sample], axis=1),
        reduce(cand[sample], axis=1),
        reduce(delta[sample], axis=1),
        count,
    )


def _coverage(clips: list[ClipScores], draw: NDArray[np.int64]) -> PairedStatistic:
    counts = np.array([row.player_frames for row in clips], np.float64)
    base = np.array([row.baseline["mesh_frames"] for row in clips], np.float64)
    cand = np.array([row.candidate["mesh_frames"] for row in clips], np.float64)
    delta = cand - base
    sampled = counts[draw].sum(axis=1)
    total = counts.sum()
    return _statistic(
        100 * base.sum() / total,
        100 * cand.sum() / total,
        100 * delta.sum() / total,
        100 * base[draw].sum(axis=1) / sampled,
        100 * cand[draw].sum(axis=1) / sampled,
        100 * delta[draw].sum(axis=1) / sampled,
        len(clips),
    )


def _amplitude(clips: list[ClipScores]) -> PairedStatistic | None:
    pairs = [row.turn_amplitudes for row in clips if row.turn_amplitudes[0].size]
    if not pairs:
        return None
    base, cand = tuple(zip(*pairs, strict=True))

    def pooled(values: tuple[NDArray[np.float64], ...]) -> float:
        return float(np.percentile(np.concatenate(values), 10))

    samples = _draw(len(pairs))
    base_draws, cand_draws = (
        np.array([pooled(tuple(values[i] for i in sample)) for sample in samples])
        for values in (base, cand)
    )
    left, right = pooled(base), pooled(cand)
    return _statistic(
        left,
        right,
        right - left,
        base_draws,
        cand_draws,
        cand_draws - base_draws,
        len(pairs),
    )


def summarize(clips: list[ClipScores]) -> dict[str, PairedStatistic | None]:
    if not clips or len({clip.clip_id for clip in clips}) != len(clips):
        raise ValueError("Expected distinct paired clips for bootstrap")
    draw = _draw(len(clips))
    return {
        **{
            key: _clip_statistic(clips, key, draw)
            for key in MAX_LOSS
            if key not in HIGHER_IS_BETTER
        },
        "mesh_coverage_pct": _coverage(clips, draw),
        "turn_amplitude_p10": _amplitude(clips),
    }


def pooled_heading(clips: list[ClipScores]) -> dict[str, dict[str, float | None]]:
    values = (
        np.concatenate(rows)
        for rows in zip(*(c.heading_errors_deg for c in clips), strict=True)
    )
    return {
        name: {"median_deg": _percentile(row, 50), "p95_deg": _percentile(row, 95)}
        for name, row in zip(("baseline", "candidate"), values, strict=True)
    }


def decision(statistics: dict[str, PairedStatistic | None]) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    for name, margin in MAX_LOSS.items():
        stat = statistics[name]
        worst_loss = (
            None
            if stat is None
            else (
                -stat.delta_ci95[0] if name in HIGHER_IS_BETTER else stat.delta_ci95[1]
            )
        )
        checks[name] = {
            "max_loss": margin,
            "worst_loss_ci95": worst_loss,
            "noninferior": worst_loss is not None and worst_loss <= margin,
            "improved": worst_loss is not None and worst_loss < 0,
        }
    primary = {
        group: {
            "noninferior": all(checks[name]["noninferior"] for name in names),
            "improved": any(checks[name]["improved"] for name in names),
        }
        for group, names in PRIMARY.items()
    }
    primary_names = {name for names in PRIMARY.values() for name in names}
    secondary_pass = all(
        checks[name]["noninferior"] for name in checks.keys() - primary_names
    )
    return {
        "rule": DECISION_RULE,
        "eligible": secondary_pass
        and all(group["noninferior"] for group in primary.values())
        and any(group["improved"] for group in primary.values()),
        "primary": primary,
        "secondary_noninferior": secondary_pass,
        "checks": checks,
    }
