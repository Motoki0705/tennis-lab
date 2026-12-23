"""Location metrics averaged over views, then clips, with clip-level intervals."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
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
SEED_SUFFIX = re.compile(r"[-_]s\d+$")  # "-s42" or "_s42" at the end of a model name
REPORT_SCHEMA = "ball_top_point_report.v1"
COMPARISON_SCHEMA = "ball_top_point_comparison.v2"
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
Runs: TypeAlias = Sequence[Scores]  # one entry per training seed of the same detector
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


def run_means(runs: Iterable[Mapping[str, float]]) -> dict[str, float]:
    """Average the runs of each clip, before clips are resampled.

    A run that is undefined in a clip is left out of that clip's average.
    """
    clips: dict[str, list[float]] = {}
    for run in runs:
        for clip, value in run.items():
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


def camera_masks(scores: Scores) -> dict[str, Masks]:
    return {
        f"camera/{camera}": {key: np.full(len(view.error), key[1] == camera) for key, view in scores.items()}
        for camera in sorted({key[1] for key in scores})
    }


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


def clip_rates(runs: Runs, metric: Callable[[Floats], float], masks: Masks | None) -> dict[str, float]:
    return run_means(clip_means(view_values(run, metric, masks)) for run in runs)


def clip_recoveries(missed_by: Runs, found_by: Runs, masks: Masks | None) -> dict[str, float]:
    """Average over every pair of a run on one side and a run on the other."""
    return run_means(clip_means(recovery(a, b, masks)) for a, b in product(missed_by, found_by))


def closest(detectors: Runs) -> Scores:
    """The best detector at each point, so its misses are those of every detector."""
    result = {}
    for key, view in detectors[0].items():
        views = [scores[key] for scores in detectors]
        best = np.argmin([v.error for v in views], axis=0)
        result[key] = Scored(
            view.index, np.choose(best, [v.error for v in views]),
            np.choose(best, [v.score for v in views]), np.choose(best, [v.valid for v in views]),
        )
    return result


def without_misses(scores: Scores, masks: Masks | None) -> dict[str, list[str]]:
    """Views and clips that have points but no miss: recovery is undefined there, not zero."""
    worst = view_values(scores, lambda e: float(e.max()), masks)
    missed = {key for key, error in worst.items() if error > FOUND_PX}
    return dict(
        views=["/".join(key) for key in sorted(worst.keys() - missed)],
        clips=sorted({clip for clip, _ in worst} - {clip for clip, _ in missed}),
    )


def _recovery_report(missed_by: Runs, found_by: Runs, masks: Masks | None) -> dict[str, Any]:
    hits_a, hits_b = [], []
    for a, b in product(missed_by, found_by):
        for key, view in a.items():
            use = np.ones(len(view.error), bool) if masks is None else masks[key]
            hits_a.append(view.error[use] <= FOUND_PX)
            hits_b.append(b[key].error[use] <= FOUND_PX)
    hit_a, hit_b = np.concatenate(hits_a), np.concatenate(hits_b)
    missed = int((~hit_a).sum())
    return dict(
        clip_mean=estimate(clip_recoveries(missed_by, found_by, masks)),
        without_misses=[without_misses(run, masks) for run in missed_by],
        # Summed over the pairs of runs, so each point counts once per pair.
        run_pairs=len(missed_by) * len(found_by),
        pooled=int((~hit_a & hit_b).sum()) / missed if missed else None,
        counts=dict(both_found=int((hit_a & hit_b).sum()), only_baseline=int((hit_a & ~hit_b).sum()),
                    only_candidate=int((~hit_a & hit_b).sum()), neither=int((~hit_a & ~hit_b).sum())),
    )


def _recovered(
    missed_by: Runs, candidate: Runs, reference: Runs | None, masks: Masks | None
) -> dict[str, Any]:
    row = dict(recovery=_recovery_report(missed_by, candidate, masks))
    if reference is not None:
        row["reference_recovery"] = _recovery_report(missed_by, reference, masks)
        row["recovery_minus_reference"] = paired(
            clip_recoveries(missed_by, reference, masks), clip_recoveries(missed_by, candidate, masks)
        )
    return row


def _shared_by_seeds(run: PredictionSet) -> dict[str, Any]:
    """What the training seeds of one detector have in common: its name and its settings.

    The seed is left out, and the names of this run's own checkpoint are replaced.
    Any other checkpoint in the settings must be the same in every run.
    """
    checkpoint = run.manifest["checkpoint"]
    own = set() if checkpoint is None else {checkpoint["sha256"], Path(checkpoint["path"]).name}
    items: dict[str, Any] = {"model": SEED_SUFFIX.sub("", run.manifest["model"])}

    def add(name: str, value: Any) -> None:
        if isinstance(value, dict) and value:
            for key, child in value.items():
                if key != "seed":
                    add(f"{name}.{key}", child)
        elif isinstance(value, str) and Path(value).name in own:
            items[name] = "<own checkpoint>"
        else:
            items[name] = value

    add("settings", run.manifest["settings"])
    return items


def _check_runs(side: str, runs: Sequence[PredictionSet]) -> None:
    """The runs of one side must be training seeds of one detector, each listed once."""
    checkpoints = [run.manifest["checkpoint"] for run in runs]
    weights = {None if checkpoint is None else checkpoint["sha256"] for checkpoint in checkpoints}
    if not runs or len(weights) != len(runs):
        # A repeated checkpoint would give one seed twice the weight.
        raise ValueError(f"{side}: each run of a detector needs its own checkpoint")
    first = _shared_by_seeds(runs[0])
    for run in runs[1:]:
        other = _shared_by_seeds(run)
        differences = [
            f"{name}: {a!r} and {b!r}" for name in sorted(first.keys() | other.keys())
            if (a := first.get(name, "<absent>")) != (b := other.get(name, "<absent>"))
        ]
        if differences:
            raise ValueError(
                f"{side}: {runs[0].manifest['model']} and {run.manifest['model']} are not training seeds "
                f"of one detector. They differ in " + "; ".join(differences)
            )


def compare(
    baseline: Sequence[PredictionSet], candidate: Sequence[PredictionSet], cases: tuple[Case, ...],
    strata: Mapping[Key, Mapping[str, Labels]], *, reference: PredictionSet | None = None,
    also_missed_by: Sequence[PredictionSet] = (), pins: Pins = MATCH_001,
) -> dict[str, Any]:
    """Paired candidate-minus-baseline differences and the recovered misses.

    Each side lists the training seeds of one detector; README.md defines how
    they are averaged. With a reference (the position-only prediction), its
    recovery of the same misses and the paired candidate-minus-reference
    recovery are added. ``also_missed_by`` adds the same rows under
    ``joint_misses`` for the points that the baseline and all of these miss.
    """
    _check_runs("baseline", baseline)
    _check_runs("candidate", candidate)
    a, b = ([score_observed(run, cases) for run in side] for side in (baseline, candidate))
    c = None if reference is None else [score_observed(reference, cases)]
    others = [score_observed(run, cases) for run in also_missed_by]
    joint = [closest([run, *others]) for run in a]
    # Every run is scored at the same reference points, so any run gives the groups.
    selections: dict[str, Masks | None] = {
        "overall": None, **pair_masks(a[0]), **label_masks(a[0], strata), **camera_masks(a[0]),
    }
    groups = {}
    for name, masks in selections.items():
        rates = [{metric: clip_rates(side, f, masks) for metric, f in METRICS.items()} for side in (a, b)]
        row: dict[str, Any] = dict(
            points=sum(len(v.error) if masks is None else int(masks[k].sum()) for k, v in a[0].items()),
            baseline={metric: estimate(clips) for metric, clips in rates[0].items()},
            candidate={metric: estimate(clips) for metric, clips in rates[1].items()},
            difference={metric: paired(rates[0][metric], rates[1][metric]) for metric in METRICS},
            **_recovered(a, b, c, masks),
        )
        if others:
            row["joint_misses"] = _recovered(joint, b, c, masks)
        groups[name] = row
    return dict(
        schema=COMPARISON_SCHEMA, pins=asdict(pins),
        baseline=[source(run) for run in baseline], candidate=[source(run) for run in candidate],
        reference=None if reference is None else source(reference),
        also_missed_by=[source(run) for run in also_missed_by],
        bootstrap=dict(replicates=REPLICATES, seed=SEED, unit="clip"), groups=groups,
    )
