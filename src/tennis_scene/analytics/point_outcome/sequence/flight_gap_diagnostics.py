"""Calibrate flight bounds and check their containment under B5 on Meiji train."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from math import ceil, floor
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.geometry import GeometryEvent
from src.tennis_scene.analytics.point_outcome.flight_bounds import (
    FlightGaps,
    contact_time_bounds,
    measured_frames,
)
from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
    V6_MANIFEST,
    read_meiji_observations,
)
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    ClipObservation,
)
from src.tennis_scene.analytics.point_outcome.sequence.perturbations import (
    LEVELS,
    SEEDS,
    Condition,
    edit_ball,
)
from src.tennis_scene.pipeline.provenance.source_identity import source_commit

_OFFSETS = np.array([-3, -2, -1, 1, 2, 3])
_INTERCEPT = np.linalg.pinv(np.polynomial.polynomial.polyvander(_OFFSETS, 2))[0]
_QUANTILE = 0.99
_BOOTSTRAP_REPLICATES = 2000
_BOOTSTRAP_SEED = 42


def _exclude_contact(usable: NDArray[np.bool_], event: GeometryEvent) -> None:
    start, stop = contact_time_bounds(event)
    usable[max(0, ceil(start)) : min(len(usable), floor(stop) + 1)] = False


def flight_residuals(clip: ClipObservation) -> NDArray[np.float64]:
    """Leave the center observation out of each seven-frame quadratic fit."""
    track = clip.track
    usable = measured_frames(track)
    first_shot = next(
        (event for event in clip.events if event.in_point and event.kind == "shot"),
        None,
    )
    if first_shot is None:
        return np.empty(0, dtype=np.float64)
    last_contact = max(event.frame for event in clip.events if event.in_point)
    usable[: first_shot.frame] = False
    usable[last_contact + 1 :] = False
    for event in clip.events:
        _exclude_contact(usable, event)
    if len(usable) < 7:
        return np.empty(0, dtype=np.float64)
    windows = np.lib.stride_tricks.sliding_window_view(usable, 7)
    centers = np.flatnonzero(windows.all(axis=1)) + 3
    samples = track.positions[centers[:, None] + _OFFSETS]
    fitted = _INTERCEPT @ samples
    return np.linalg.norm(track.positions[centers] - fitted, axis=1)


def calibrate(clips: Sequence[ClipObservation]) -> dict[str, Any]:
    per_clip = [flight_residuals(clip) for clip in clips]
    contributing = [row for row in per_clip if len(row)]
    if len(contributing) < 2:
        raise ValueError(
            "Flight-gap calibration needs measured flights in multiple clips"
        )
    rng = np.random.default_rng(_BOOTSTRAP_SEED)
    draws = rng.integers(
        len(contributing), size=(_BOOTSTRAP_REPLICATES, len(contributing))
    )
    resampled_quantiles = [
        np.quantile(np.concatenate([contributing[index] for index in draw]), _QUANTILE)
        for draw in draws
    ]
    residuals = np.concatenate(contributing)
    upper = float(np.quantile(resampled_quantiles, 0.95))
    return {
        "clips": len(clips),
        "contributing_clips": len(contributing),
        "measured_targets": len(residuals),
        "quantile": _QUANTILE,
        "residual_quantile_m": float(np.quantile(residuals, _QUANTILE)),
        "bootstrap_replicates": _BOOTSTRAP_REPLICATES,
        "bootstrap_seed": _BOOTSTRAP_SEED,
        "bootstrap_upper_95_m": upper,
        "measurement_error_m": ceil(upper * 100) / 100,
    }


def _coverage(
    root: Path,
    measurement_error_m: float,
) -> dict[str, Any]:
    original = read_meiji_observations(
        root,
        boundaries="observed",
        opening="unknown",
        identity=None,
    )
    train = {clip.clip_id for clip in original.release.clips if clip.split == "train"}
    ordinals = {
        key: index
        for index, key in enumerate(
            sorted(clip.clip_id for clip in original.release.clips)
        )
    }
    rows = {}
    for strength in (*LEVELS["B5"], 0.01):
        for seed in SEEDS:
            case = Condition("B5", strength, seed)
            counts: Counter[str] = Counter(
                dict.fromkeys(
                    (
                        "deleted_valid",
                        "deleted_measured",
                        "interpolation",
                        "interpolation_inside",
                        "extrapolation",
                        "extrapolation_inside",
                    ),
                    0,
                )
            )
            holds: Counter[str] = Counter()
            for clip in original.match.clips:
                if clip.clip_id not in train:
                    continue
                edited, _ = edit_ball(clip.track, case, ordinals[clip.clip_id])
                measured = measured_frames(edited)
                deleted = np.flatnonzero(measured_frames(clip.track) & ~edited.valid)
                counts["deleted_valid"] += int((clip.track.valid & ~edited.valid).sum())
                counts["deleted_measured"] += len(deleted)
                if not len(deleted):
                    continue
                gaps = FlightGaps(
                    edited,
                    measured,
                    clip.events,
                    original.match.profile,
                    measurement_error_m,
                    excluded_contact_windows=clip.excluded_contact_windows,
                )
                for first, last in gaps.runs(0, len(measured) - 1):
                    targets = deleted[(first <= deleted) & (deleted <= last)]
                    if not len(targets):
                        continue
                    envelope, hold = gaps.certify(first, last)
                    if envelope is None:
                        assert hold is not None
                        holds[hold] += len(targets)
                        continue
                    centers, radii = envelope.positions(targets.astype(np.float64))
                    distances = np.linalg.norm(
                        clip.track.positions[targets] - centers, axis=1
                    )
                    kind = (
                        "interpolation"
                        if envelope.first < targets[0] < envelope.last
                        else "extrapolation"
                    )
                    counts[kind] += len(targets)
                    counts[f"{kind}_inside"] += int((distances <= radii).sum())
            rows[case.label] = {**counts, "held": dict(holds)}
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meiji", type=Path)
    parser.add_argument("--measurement-error-m", type=float)
    args = parser.parse_args()
    if args.measurement_error_m is None:
        original = read_meiji_observations(
            args.meiji,
            boundaries="observed",
            opening="unknown",
            identity=None,
        )
        train = {
            clip.clip_id for clip in original.release.clips if clip.split == "train"
        }
        result = calibrate(
            [clip for clip in original.match.clips if clip.clip_id in train]
        )
    else:
        result = {
            "measurement_error_m": args.measurement_error_m,
            "B5": _coverage(args.meiji, args.measurement_error_m),
        }
    print(
        json.dumps(
            {
                "commit": source_commit(),
                "manifest_sha256": V6_MANIFEST,
                "split": "train",
                **result,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
