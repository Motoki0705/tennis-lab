"""Score a fixed prediction against the two references at the declared widths."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from fixed_inputs import FixedInputs, source_diagonal_scale
from numpy.typing import NDArray
from predict import CONDITIONS

from src.tennis_scene.evaluation.ball3d.loco import ModelEvidence, load_loco_run
from src.tennis_scene.evaluation.ball3d.loco_reference import (
    Ball2DReference,
    EventReference,
)
from src.tennis_scene.evaluation.ball3d.loco_scoring import (
    ClipScore,
    _detection_rates,
    paired_bootstrap,
    paired_loco_summary,
    score_loco,
    score_rule_events,
    summarize_cohort,
)
from src.tennis_scene.evaluation.ball3d.storage import read_json
from src.tennis_scene.pipeline.provenance.artifacts import document_digest

WIDTHS = (10, 4, 20)
SCOPES = ("all_frames", "shot", "bounce", "net", "away")
STRATA = (
    "observed",
    "candidate_supported",
    "estimated",
    "interpolated",
    "approved_all",
)
COMPARISONS = (
    ("R", "C"),
    *(("C", name) for name in CONDITIONS[2:]),
    ("W1", "W8"),
    ("G1", "G8"),
    ("W8", "G8"),
    ("G8-cont", "G8"),
)


def match_counts(
    original: Mapping[str, Any],
    error: NDArray[np.float64],
    emitted: NDArray[np.bool_],
    raw_error: NDArray[np.float64],
    raw_emitted: NDArray[np.bool_],
    present: NDArray[np.bool_],
    width: float,
) -> dict[str, Any]:
    """Replace only the counts that depend on the match width."""
    hit = present & emitted & (error < width)
    raw_hit = present & raw_emitted & (raw_error < width)
    wrong = present & raw_emitted & ~raw_hit
    tp = int(hit.sum())
    updates = {
        "tp": tp,
        "fp": original["outputs"] - tp,
        "fn": original["positives"] - tp,
        "raw_wrong_present": int(wrong.sum()),
        "raw_correct": int(raw_hit.sum()),
        "recovered": int((wrong & hit).sum()),
        "false_rejected": int((raw_hit & ~emitted).sum()),
        "regressed": int((raw_hit & emitted & ~hit).sum()),
    }
    counts = {**original, **updates}
    return {**counts, **_detection_rates(counts)}


def candidate_hits(
    evidence: ModelEvidence,
    reference: Ball2DReference,
    width: float,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    before, after = [], []
    for index, view in enumerate(evidence.views):
        pool = view.candidates
        if pool is None or pool.uv_px.shape[1] != 8:
            raise ValueError(
                "Require the common eight-slot candidate evidence in every camera"
            )
        hits = (
            np.linalg.norm(pool.uv_px - reference.uv_px[index, :, None, :], axis=-1)
            < width
        )
        before.append(hits & pool.available)
        after.append(hits & pool.eligible)
    return np.stack(before), np.stack(after)


def summarize_oracle(
    before: NDArray[np.bool_],
    after: NDArray[np.bool_],
    raw_emitted: NDArray[np.bool_],
    present: NDArray[np.bool_],
) -> dict[str, dict[str, int | float | None]]:
    k1_after, k8_after = after[..., 0], after.any(axis=-1)
    k8_before = before.any(axis=-1)
    raw_wrong = present & raw_emitted & ~k1_after
    candidates = {
        "top1_before": (before[..., 0], present),
        "top1_after": (k1_after, present),
        "top8_before": (k8_before, present),
        "top8_after": (k8_after, present),
        "no_correct_top8_before": (~k8_before, present),
        "no_correct_top8_after": (~k8_after, present),
        "raw_wrong_top8_before": (k8_before, raw_wrong),
        "raw_wrong_top8_after": (k8_after, raw_wrong),
    }
    result = {}
    for name, (matches, denominator) in candidates.items():
        hits, total = int((matches & denominator).sum()), int(denominator.sum())
        result[name] = {
            "hits": hits,
            "eligible": total,
            "rate": hits / total if total else None,
        }
    return result


def with_match_width(
    core: ClipScore, evidence: ModelEvidence, match_px: float
) -> ClipScore:
    """Keep the fixed LOCO, windows, gross errors and source masks from the evaluator."""
    reference = core.reference
    if core.events is None:
        raise ValueError("This run requires pinned event windows")
    scopes = {
        "all_frames": np.ones(reference.identity.num_frames, bool),
        **core.events.windows(),
    }
    raw, emitted = core.readouts["raw"]
    before, after = candidate_hits(evidence, reference, match_px)
    strata = {}
    for stratum, region in core.report["strata"].items():
        present = reference.present[stratum]
        oracle = summarize_oracle(before, after, emitted, present)
        strata[stratum] = {
            "scopes": {
                scope: {
                    **row,
                    "readouts_2d": {
                        name: match_counts(
                            row["readouts_2d"][name],
                            error,
                            available,
                            raw,
                            emitted,
                            present & scopes[scope],
                            match_px,
                        )
                        for name, (error, available) in core.readouts.items()
                    },
                }
                for scope, row in region["scopes"].items()
            },
            "candidate_oracle": oracle,
        }
    return replace(
        core,
        report={**core.report, "match_px_strict_below": match_px, "strata": strata},
    )


def scoring_inputs(
    fixed: FixedInputs,
    prepared: Path,
    manifest: dict[str, Any],
    clips: list[str],
) -> dict[str, tuple[ModelEvidence, dict[str, Ball2DReference], EventReference]]:
    inputs = {}
    for clip in clips:
        evidence, _, _ = fixed.load_prepared(
            clip, prepared / clip, manifest["clips"][clip]
        )
        refs, events = fixed.references(evidence.manifest.identity)
        inputs[clip] = evidence, refs, events
    return inputs


def score_method(
    fixed: FixedInputs,
    method_dir: Path,
    scores_from: dict[
        str, tuple[ModelEvidence, dict[str, Ball2DReference], EventReference]
    ],
    *,
    widths: tuple[int, ...] = WIDTHS,
) -> tuple[dict[str, Any], dict[str, dict[int, list[ClipScore]]]]:
    receipt: dict[str, Any] = read_json(method_dir / "predictions.json")
    if set(receipt["results"]) != scores_from.keys():
        raise ValueError("All fixed clips must have predictions before scoring")
    scores: dict[str, dict[int, list[ClipScore]]] = {
        ref: {w: [] for w in widths} for ref in ("external", "audit")
    }
    for clip, (evidence, refs, events) in scores_from.items():
        geometry = fixed.geometry(clip)
        run = load_loco_run(
            method_dir / clip / "loco",
            expected_sha256=receipt["results"][clip]["run_sha256"],
        )
        if (
            run.code_commit != receipt["code_commit"]
            or run.method != receipt["condition"]
            or run.method_config != receipt["config"]
        ):
            raise ValueError(
                "Prediction config or commit differs from the recorded method"
            )
        scale = source_diagonal_scale(geometry.identity.source_size_wh)
        for key, reference in refs.items():
            core = score_loco(geometry, evidence, run, reference, events)
            for w in widths:
                # Four source pixels retain the existing BallDetectionMetrics sensitivity.
                threshold = float(w) if w == 4 else w * scale
                report = with_match_width(core, evidence, threshold)
                if w == 4:
                    for stratum in core.report["strata"]:
                        if (
                            report.report["strata"][stratum]["scopes"]
                            != core.report["strata"][stratum]["scopes"]
                        ):
                            raise ValueError(
                                "4 px sensitivity differs from the existing scoring contract"
                            )
                scores[key][w].append(report)
    return receipt, scores


def pool_metrics(
    fixed: FixedInputs, split: str, by_width: dict[int, list[ClipScore]]
) -> dict[str, Any]:
    result = {}
    for width, cohort in by_width.items():
        strata = cohort[0].reference.present
        result[str(width)] = {
            stratum: {
                scope: summarize_cohort(
                    cohort, fixed.inventory, split=split, stratum=stratum, scope=scope
                )
                for scope in SCOPES
            }
            for stratum in strata
        }
        result[str(width)]["source_threshold_px_by_size"] = {
            "x".join(map(str, score.run.identity.source_size_wh)): score.report[
                "match_px_strict_below"
            ]
            for score in cohort
        }
    return result


def pooled_camera_loco(cohort: list[ClipScore]) -> dict[str, Any]:
    """Retain the four held-out fold diagnostics on the same declared denominators."""
    result: dict[str, Any] = {}
    for stratum in cohort[0].reference.present:
        result[stratum] = {}
        for i, cam in enumerate(cohort[0].run.identity.camera_ids):
            rows = [
                score.report["strata"][stratum]["scopes"]["all_frames"][
                    "loco_by_camera"
                ][cam]
                for score in cohort
            ]
            counts = {
                name: sum(row[name] for row in rows)
                for name in (
                    "eligible",
                    "projected",
                    "no_3d",
                    "invalid_projection",
                    "above_threshold",
                    "failures",
                )
            }
            values = np.concatenate(
                [
                    score.loco_error_px[
                        i,
                        score.reference.present[stratum][i]
                        & np.isfinite(score.loco_error_px[i]),
                    ]
                    for score in cohort
                ]
            )
            total = counts["eligible"]
            result[stratum][cam] = {
                **counts,
                "coverage": counts["projected"] / total if total else None,
                "failure_rate": counts["failures"] / total if total else None,
                "median_p90_p95_source_px": np.percentile(values, [50, 90, 95]).tolist()
                if len(values)
                else None,
            }
    return result


def event_metrics(
    receipt: dict[str, Any],
    scores_from: dict[
        str, tuple[ModelEvidence, dict[str, Ball2DReference], EventReference]
    ],
) -> dict[str, Any]:
    refs: dict[str, list[EventReference]] = {
        name: []
        for name in (
            "all_annotated",
            *(f"external_{s}" for s in STRATA),
            "audit_observed",
        )
    }
    for _, labels, events in scores_from.values():
        refs["all_annotated"].append(events)
        for source, positions in labels.items():
            for stratum, mask in positions.present.items():
                coverage = events.coverage & np.any(
                    mask | positions.confirmed_absent, axis=0
                )
                refs[f"{source}_{stratum}"].append(
                    replace(
                        events,
                        coverage=coverage,
                        sha256=document_digest(
                            [events.sha256, positions.sha256, stratum]
                        ),
                    )
                )
    result = {}
    for name, scoped in refs.items():
        result[name] = {
            "covered_source_frames": sum(int(ref.coverage.sum()) for ref in scoped),
            "folds": {
                fold: score_rule_events(
                    {
                        clip: {
                            kind: np.array(frames, np.int64)
                            for kind, frames in row["rule_events"][fold].items()
                        }
                        for clip, row in receipt["results"].items()
                    },
                    scoped,
                )
                for fold in ("all_views", *scoped[0].identity.camera_ids)
            },
        }
    return result


def primary(fixed: FixedInputs, split: str, scores: list[ClipScore]) -> dict[str, Any]:
    return {
        scope: summarize_cohort(
            scores, fixed.inventory, split=split, stratum="observed", scope=scope
        )
        for scope in SCOPES
    }


def costs(receipt: dict[str, Any]) -> dict[str, Any]:
    clips = receipt["cost_by_clip"]
    total_frames = sum(row["frames"] for row in clips.values())
    sums = {
        k: sum(row[k] for row in clips.values())
        for k in next(iter(clips.values()))
        if k != "frames"
    }
    all_view = sums["selector_cpu_s"] + sums["all_views_cpu_s"]
    return {
        "peak_rss_kib": receipt["peak_rss_kib"],
        "additional_gpu_seconds": receipt["additional_gpu_seconds"],
        "wall_seconds": receipt["wall_seconds"],
        "cpu_s_per_clip_all_views": all_view / len(clips),
        "cpu_ms_per_source_frame_all_views": 1000 * all_view / total_frames,
        "sums": sums,
        "by_clip": clips,
    }


def paired_metrics(
    fixed: FixedInputs,
    split: str,
    scores: dict[str, dict[str, dict[int, list[ClipScore]]]],
) -> dict[str, Any]:
    result = {}
    for left, right in COMPARISONS:
        by_ref = {}
        for ref in ("external", "audit"):
            lhs, rhs = scores[left][ref], scores[right][ref]
            by_ref[ref] = {
                "bootstrap_observed": {
                    str(w): paired_bootstrap(
                        lhs[w],
                        rhs[w],
                        fixed.inventory,
                        split=split,
                        resamples=fixed.plan["bootstrap_resamples"],
                        seed=fixed.plan["bootstrap_seed"],
                    )
                    for w in WIDTHS
                },
                "projection_pairs": {
                    stratum: {
                        scope: paired_loco_summary(
                            lhs[10],
                            rhs[10],
                            fixed.inventory,
                            split=split,
                            stratum=stratum,
                            scope=scope,
                        )
                        for scope in SCOPES
                    }
                    for stratum in lhs[10][0].reference.present
                },
            }
        result[f"{left}_to_{right}"] = by_ref
    return result
