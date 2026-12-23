"""Location metrics averaged over views, then clips, with clip-level intervals."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.tasks.ball_detection.evaluation.top_point.cases import (
    MATCH_001,
    AuditPoints,
    Case,
    Key,
    Labels,
    Pins,
)
from src.tasks.ball_detection.evaluation.top_point.predictions import (
    PredictionSet,
    TopPoints,
)

FOUND_PX, PRECISE_PX = 64.0, 20.0
THRESHOLDS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
REPLICATES, SEED = 10_000, 42
REPORT_SCHEMA = "ball_top_point_report.v1"
COMPARISON_SCHEMA = "ball_top_point_comparison.v1"
Floats: TypeAlias = NDArray[np.float64]
Mask: TypeAlias = NDArray[np.bool_]


@dataclass(frozen=True)
class Scored:
    """Errors at the reference points of one view; no candidate means infinite."""

    index: NDArray[np.int64]  # position on the 30 Hz axis
    error: Floats
    score: Floats
    valid: Mask


Scores = dict[Key, Scored]
Masks = dict[Key, Mask]


def score_points(prediction: TopPoints, index: NDArray[np.int64], truth: Floats) -> Scored:
    if truth.shape != (len(index), 2) or not np.isfinite(truth).all():
        raise ValueError("Every reference point needs a finite position")
    valid = prediction.valid[index]
    distance = np.linalg.norm(prediction.xy[index].astype(np.float64) - truth, axis=1)
    return Scored(index, np.where(valid, distance, np.inf), prediction.score[index].astype(np.float64), valid)


def score_observed(predictions: PredictionSet, cases: tuple[Case, ...]) -> Scores:
    scores = {}
    for case in cases:
        index = np.flatnonzero(case.observed)
        if not len(index):
            raise ValueError(f"{case.key}: no observed point on the 30 Hz axis")
        scores[case.key] = score_points(predictions.points[case.key], index, case.xy[index])
    return scores


def quantile(error: Floats, q: float) -> float:
    """Linear quantile; infinite when it touches a frame without a candidate."""
    ordered = np.sort(error)
    position = q * (len(ordered) - 1)
    low, high = int(np.floor(position)), int(np.ceil(position))
    if not np.isfinite(ordered[high]):
        return float("inf")
    return float(ordered[low] + (position - low) * (ordered[high] - ordered[low]))


METRICS: dict[str, Callable[[Floats], float]] = {
    "within_64px": lambda e: float((e <= FOUND_PX).mean()),
    "within_20px": lambda e: float((e <= PRECISE_PX).mean()),
    "median_px": lambda e: quantile(e, 0.5),
    "p90_px": lambda e: quantile(e, 0.9),
}


def clip_means(values: Mapping[Key, float]) -> dict[str, float]:
    """Average the views of each clip. Undefined views must already be left out."""
    clips: dict[str, list[float]] = {}
    for (clip, _), value in values.items():
        clips.setdefault(clip, []).append(value)
    return {clip: float(np.mean(v)) for clip, v in clips.items()}


def finite(value: float) -> float | None:
    """JSON has no infinity: null means the statistic fell on a missing candidate."""
    return float(value) if np.isfinite(value) else None


def estimate(clips: Mapping[str, float]) -> dict[str, Any]:
    """Mean over clips and its percentile interval from resampling whole clips."""
    if not clips:
        return dict(value=None, ci95=None, clips=0)
    values = np.array([clips[name] for name in sorted(clips)])
    interval = None
    if len(values) > 1 and np.isfinite(values).all():
        draws = np.random.default_rng(SEED).integers(len(values), size=(REPLICATES, len(values)))
        interval = np.asarray(np.quantile(values[draws].mean(axis=1), (0.025, 0.975))).tolist()
    return dict(value=finite(float(values.mean())), ci95=interval, clips=len(values))


def paired(a: Mapping[str, float], b: Mapping[str, float]) -> dict[str, Any]:
    """Clip-wise ``b - a``. Both sides must be defined on the same clips."""
    if a.keys() != b.keys():
        raise ValueError("Paired differences need the same clips on both sides")
    if not all(np.isfinite([*a.values(), *b.values()])):
        return dict(value=None, ci95=None, clips=len(a))
    return estimate({clip: b[clip] - a[clip] for clip in a})


def view_values(
    scores: Scores, metric: Callable[[Floats], float], masks: Masks | None = None
) -> dict[Key, float]:
    result = {}
    for key, view in scores.items():
        error = view.error if masks is None else view.error[masks[key]]
        if len(error):
            result[key] = metric(error)
    return result


def summarize(scores: Scores, masks: Masks | None = None) -> dict[str, Any]:
    """Primary clip averages, and the pooled values of all points for reference."""
    selected = [
        (view.error, view.valid) if masks is None else (view.error[masks[key]], view.valid[masks[key]])
        for key, view in scores.items()
    ]
    error = np.concatenate([e for e, _ in selected])
    return dict(
        points=len(error),
        views=sum(len(e) > 0 for e, _ in selected),
        no_candidate=int(sum((~v).sum() for _, v in selected)),
        clip_mean={
            name: estimate(clip_means(view_values(scores, metric, masks)))
            for name, metric in METRICS.items()
        },
        pooled={
            name: finite(metric(error)) if len(error) else None
            for name, metric in METRICS.items()
        },
    )


def pair_masks(scores: Scores) -> dict[str, Masks]:
    """First and second frame of the two-frame groups that V-JEPA encodes together."""
    return {
        f"pair/{name}": {key: view.index % 2 == slot for key, view in scores.items()}
        for slot, name in enumerate(("first", "second"))
    }


def label_masks(scores: Scores, strata: Mapping[Key, Mapping[str, Labels]]) -> dict[str, Masks]:
    groups: dict[str, Masks] = {}
    for name in next(iter(strata.values())):
        labels = {key: strata[key][name][view.index] for key, view in scores.items()}
        for value in sorted({str(v) for row in labels.values() for v in row}):
            groups[f"{name}/{value}"] = {key: row == value for key, row in labels.items()}
    return groups


def threshold_table(scores: Scores) -> list[dict[str, Any]]:
    """Accepted share, and the share of accepted points farther than 64 px."""
    table = []
    for threshold in THRESHOLDS:
        accepted = {k: v.valid & (v.score >= threshold) for k, v in scores.items()}
        wrong = {k: accepted[k] & (v.error > FOUND_PX) for k, v in scores.items()}
        count, points = sum(int(a.sum()) for a in accepted.values()), sum(map(len, accepted.values()))
        errors = sum(int(w.sum()) for w in wrong.values())
        table.append(dict(
            threshold=threshold,
            accepted_rate=estimate(clip_means({k: float(a.mean()) for k, a in accepted.items()})),
            wrong_rate=estimate(clip_means({
                k: float(wrong[k].sum() / a.sum()) for k, a in accepted.items() if a.any()
            })),
            pooled=dict(points=points, accepted=count, wrong=errors, accepted_rate=count / points,
                        wrong_rate=errors / count if count else None),
        ))
    return table


def select(scores: Scores, axis: int, value: str) -> Scores:
    return {key: view for key, view in scores.items() if key[axis] == value}


def source(predictions: PredictionSet) -> dict[str, Any]:
    fields = ("model", "checkpoint", "settings", "commit", "uncommitted_source", "run_id")
    return dict(
        {name: predictions.manifest[name] for name in fields},
        manifest_sha256=predictions.manifest_sha256,
    )


def report(
    predictions: PredictionSet, cases: tuple[Case, ...],
    strata: Mapping[Key, Mapping[str, Labels]], audit: AuditPoints, *, pins: Pins = MATCH_001,
) -> dict[str, Any]:
    scores = score_observed(predictions, cases)
    audited = {
        key: score_points(predictions.points[key], index, audit.xy[key])
        for key, index in audit.index.items()
    }
    groups = {**pair_masks(scores), **label_masks(scores, strata)}
    return dict(
        schema=REPORT_SCHEMA, pins=asdict(pins), prediction=source(predictions),
        bootstrap=dict(replicates=REPLICATES, seed=SEED, unit="clip"),
        frames=sum(len(case.frame) for case in cases),
        overall=summarize(scores),
        groups={name: summarize(scores, masks) for name, masks in groups.items()},
        cameras={c: summarize(select(scores, 1, c)) for c in sorted({k[1] for k in scores})},
        clips={c: summarize(select(scores, 0, c)) for c in sorted({k[0] for k in scores})},
        views={"/".join(key): summarize({key: view}) for key, view in scores.items()},
        thresholds=threshold_table(scores),
        visual_audit=dict(
            total=audit.total, off_grid=audit.off_grid, overall=summarize(audited),
            groups={name: summarize(audited, masks) for name, masks in pair_masks(audited).items()},
        ),
    )


def recovery(missed_by: Scores, found_by: Scores, masks: Masks | None) -> dict[Key, float]:
    """Share of the first detector's misses (over 64 px) that the second one finds."""
    result = {}
    for key, view in missed_by.items():
        missed = view.error > FOUND_PX
        if masks is not None:
            missed &= masks[key]
        if missed.any():
            result[key] = float((found_by[key].error[missed] <= FOUND_PX).mean())
    return result


def _recovery_report(a: Scores, b: Scores, masks: Masks | None) -> dict[str, Any]:
    use = {key: np.ones(len(view.error), bool) if masks is None else masks[key] for key, view in a.items()}
    hit_a = np.concatenate([a[key].error[mask] <= FOUND_PX for key, mask in use.items()])
    hit_b = np.concatenate([b[key].error[mask] <= FOUND_PX for key, mask in use.items()])
    missed = int((~hit_a).sum())
    return dict(
        clip_mean=estimate(clip_means(recovery(a, b, masks))),
        pooled=int((~hit_a & hit_b).sum()) / missed if missed else None,
        counts=dict(both_found=int((hit_a & hit_b).sum()), only_baseline=int((hit_a & ~hit_b).sum()),
                    only_candidate=int((~hit_a & hit_b).sum()), neither=int((~hit_a & ~hit_b).sum())),
    )


def compare(
    baseline: PredictionSet, candidate: PredictionSet, cases: tuple[Case, ...],
    *, reference: PredictionSet | None = None, pins: Pins = MATCH_001,
) -> dict[str, Any]:
    """Paired candidate-minus-baseline differences and the recovered misses.

    With a reference (the position-only prediction), its recovery of the same
    misses and the paired candidate-minus-reference recovery are added.
    """
    a, b = score_observed(baseline, cases), score_observed(candidate, cases)
    c = None if reference is None else score_observed(reference, cases)
    selections: dict[str, Masks | None] = {"overall": None, **pair_masks(a)}
    groups = {}
    for name, masks in selections.items():
        row = dict(
            difference={
                metric: paired(clip_means(view_values(a, f, masks)), clip_means(view_values(b, f, masks)))
                for metric, f in METRICS.items()
            },
            recovery=_recovery_report(a, b, masks),
        )
        if c is not None:
            row["reference_recovery"] = _recovery_report(a, c, masks)
            row["recovery_minus_reference"] = paired(
                clip_means(recovery(a, c, masks)), clip_means(recovery(a, b, masks))
            )
        groups[name] = row
    return dict(
        schema=COMPARISON_SCHEMA, pins=asdict(pins),
        baseline=source(baseline), candidate=source(candidate),
        reference=None if reference is None else source(reference),
        bootstrap=dict(replicates=REPLICATES, seed=SEED, unit="clip"), groups=groups,
    )
