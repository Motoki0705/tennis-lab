"""Measure selection, smoothing and opportunities for the two conditional additions."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from fixed_inputs import FixedInputs, Trace, source_diagonal_scale
from measure import COMPARISONS, candidate_hits
from numpy.typing import NDArray
from predict import TRACE_SCHEMA

from src.tennis_scene.evaluation.ball3d.loco_scoring import ClipScore
from src.tennis_scene.evaluation.ball3d.storage import load_typed
from src.tennis_scene.pipeline.components.ball.selection.contracts import (
    SelectionReason,
)
from src.tennis_scene.pipeline.observation_types import inside_image


def summarize_2d_pairs(
    scores: dict[str, dict[str, dict[int, list[ClipScore]]]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for left, right in COMPARISONS:
        result[f"{left}_to_{right}"] = {}
        for source in ("external", "audit"):
            cohorts = list(
                zip(scores[left][source][10], scores[right][source][10], strict=True)
            )
            by_status = {}
            for status in cohorts[0][0].reference.present:
                counts: Counter[str] = Counter()
                errors: dict[str, list[NDArray[np.float64]]] = {
                    name: []
                    for name in (
                        "common_baseline",
                        "common_candidate",
                        "recovered_candidate",
                        "lost_baseline",
                    )
                }
                for a, b in cohorts:
                    if (
                        a.run.identity != b.run.identity
                        or a.reference.sha256 != b.reference.sha256
                    ):
                        raise ValueError("Pair must use the same clip and reference")
                    identity = a.run.identity
                    known = a.reference.present[status]
                    lerror, lselected = a.readouts["selected"]
                    rerror, rselected = b.readouts["selected"]
                    lv, rv = known & lselected, known & rselected
                    common, recovered, lost = lv & rv, ~lv & rv, lv & ~rv
                    threshold = 10 * source_diagonal_scale(identity.source_size_wh)
                    lh, rh = lv & (lerror < threshold), rv & (rerror < threshold)
                    counts.update(
                        {
                            "eligible": int(known.sum()),
                            "common_emitted": int(common.sum()),
                            "recovered_emitted": int(recovered.sum()),
                            "lost_emitted": int(lost.sum()),
                            "new_matches": int((~lh & rh).sum()),
                            "lost_matches": int((lh & ~rh).sum()),
                        }
                    )
                    errors["common_baseline"].append(lerror[common])
                    errors["common_candidate"].append(rerror[common])
                    errors["recovered_candidate"].append(rerror[recovered])
                    errors["lost_baseline"].append(lerror[lost])
                quantiles = {}
                for label, rows in errors.items():
                    values = np.concatenate(rows)
                    quantiles[label] = (
                        np.percentile(values, [50, 90, 95]).tolist()
                        if len(values)
                        else None
                    )
                by_status[status] = {**counts, "median_p90_p95_source_px": quantiles}
            result[f"{left}_to_{right}"][source] = by_status
    return result


def bounded_holes(
    observed: NDArray[np.bool_], timestamps: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """Use a conservative 0.20 s limit from the left to the right observation."""
    bounded = np.zeros_like(observed)
    anchors = np.flatnonzero(observed)
    for left, right in zip(anchors[:-1], anchors[1:], strict=True):
        if right > left + 1 and timestamps[right] - timestamps[left] <= 0.20 + 1e-9:
            bounded[left + 1 : right] = True
    return bounded


def opportunities(
    fixed: FixedInputs,
    prepared: Path,
    manifest: dict[str, Any],
    method_locations: dict[str, Path],
    receipts: dict[str, Any],
    scores: dict[str, dict[str, dict[int, list[ClipScore]]]],
    recommended: str,
) -> dict[str, Any]:
    chosen = scores[recommended]
    g8 = scores["G8"]
    results: dict[str, Any] = {}
    for source in ("external", "audit"):
        locos: Counter[str] = Counter()
        gaps: Counter[str] = Counter()
        examples = []
        for a, b in zip(g8[source][10], chosen[source][10], strict=True):
            identity = a.run.identity
            clip = identity.clip_id
            evidence, _, _ = fixed.load_prepared(
                clip, prepared / clip, manifest["clips"][clip]
            )
            width = 10 * source_diagonal_scale(identity.source_size_wh)
            _, after = candidate_hits(evidence, a.reference, width)
            a_error, a_valid = a.readouts["before_loess"]
            raw_error, raw_emitted = a.readouts["raw"]
            raw_wrong = raw_emitted & (raw_error >= width)
            _, b_valid = b.readouts["selected"]
            known = a.reference.present["observed"]
            locos["visible"] += int(known.sum())
            gaps["visible"] += int(known.sum())
            for i, (camera, view, fold) in enumerate(
                zip(
                    fixed.geometry(clip).cameras,
                    evidence.views,
                    a.run.folds[1:],
                    strict=True,
                )
            ):
                pool, times = view.candidates, view.timestamps_seconds
                if pool is None or times is None:
                    raise ValueError("Required opportunity diagnostic input missing")
                usable_match = after[i].any(axis=1) & known[i]
                failed = usable_match & (~a_valid[i] | (a_error[i] >= width))
                missed = failed & ~a_valid[i]
                wrong_output = failed & a_valid[i]
                lower_rank_only = failed & ~after[i, :, 0]
                uv, forward = camera.project(fold.result.positions)
                projectable = (
                    fold.result.valid
                    & forward
                    & inside_image(uv, identity.source_size_wh)
                )
                residual = np.linalg.norm(pool.uv_px - uv[:, None, :], axis=-1)
                nearest = np.argmin(np.where(pool.eligible, residual, np.inf), axis=1)
                index = np.arange(identity.num_frames)
                supported = (
                    failed
                    & projectable
                    & (a.loco_error_px[i] <= 2 * width)
                    & after[i, index, nearest]
                )
                lower_rank_supported = supported & lower_rank_only
                locos.update(
                    {
                        "any_eligible_match": int(usable_match.sum()),
                        "eligible_match_but_g8_missed": int(missed.sum()),
                        "eligible_match_but_g8_wrong_position": int(wrong_output.sum()),
                        "eligible_match_only_at_lower_rank_and_g8_failed": int(
                            lower_rank_only.sum()
                        ),
                        "nearest_eligible_match_supported_by_loco": int(
                            supported.sum()
                        ),
                        "lower_rank_match_supported_by_loco": int(
                            lower_rank_supported.sum()
                        ),
                    }
                )
                # Earlier-source choice and exact rejected rank are part of the receipt for the val examples.
                if lower_rank_supported.any():
                    sha = receipts["G8"]["results"][clip]["trace_sha256"][
                        view.camera_id
                    ]
                    trace = load_typed(
                        method_locations["G8"] / clip / "trace" / view.camera_id,
                        Trace,
                        schema=TRACE_SCHEMA,
                        expected_sha256=sha,
                    )
                    for frame in np.flatnonzero(lower_rank_supported):
                        examples.append(
                            {
                                "clip_id": clip,
                                "camera": view.camera_id,
                                "frame": int(frame),
                                "g8_rank": int(trace.rank[frame]),
                                "g8_reason": SelectionReason(trace.reason[frame]).name,
                                "nearest_rank": int(nearest[frame]) + 1,
                                "nearest_score": float(
                                    pool.scores[frame, nearest[frame]]
                                )
                                if pool.scores is not None
                                else None,
                                "loco_error_px": float(a.loco_error_px[i, frame]),
                            }
                        )
                gap = (
                    known[i]
                    & bounded_holes(b_valid[i], times)
                    & ~b.reference.confirmed_absent[i]
                )
                missing = known[i] & ~b_valid[i]
                gaps.update(
                    {
                        "missing": int(missing.sum()),
                        "short_bracketed": int(gap.sum()),
                        "short_raw_wrong": int((gap & raw_wrong[i]).sum()),
                        "short_raw_missing": int((gap & ~raw_emitted[i]).sum()),
                        "short_raw_correct": int(
                            (gap & raw_emitted[i] & ~raw_wrong[i]).sum()
                        ),
                        "short_no_eligible_match": int(
                            (gap & ~after[i].any(axis=1)).sum()
                        ),
                    }
                )
        results[source] = {
            "M": dict(locos),
            "M_examples": sorted(examples, key=lambda row: row["loco_error_px"])[:20],
            "I": dict(gaps),
        }
    return {"I_base": recommended, "max_bracket_seconds": 0.20, "references": results}


def selection_traces(
    method_dir: Path,
    receipt: dict[str, Any],
    cohort: list[ClipScore],
) -> dict[str, Any]:
    reasons: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    selected_shifts = []
    for score in cohort:
        identity = score.run.identity
        clip = identity.clip_id
        event_windows = score.events.windows() if score.events is not None else {}
        for index, cam in enumerate(identity.camera_ids):
            trace = load_typed(
                method_dir / clip / "trace" / cam,
                Trace,
                schema=TRACE_SCHEMA,
                expected_sha256=receipt["results"][clip]["trace_sha256"][cam],
            )
            observed = trace.selected.observed
            before = trace.selected.before_loess_uv_px
            reasons.update(
                {
                    SelectionReason(i).name: int(n)
                    for i, n in zip(
                        *np.unique(trace.reason, return_counts=True), strict=True
                    )
                }
            )
            counts["selected"] += int(observed.sum())
            counts["rank_above_1"] += int((trace.rank > 1).sum())
            if trace.track_start is not None:
                counts["track_starts"] += int(trace.track_start.sum())
            if before is not None:
                selected_shifts.append(
                    np.linalg.norm(
                        trace.selected.uv_px[observed] - before[observed], axis=1
                    )
                )
                near = score.reference.present["observed"][index]
                b_err, b_mask = score.readouts["before_loess"]
                a_err, a_mask = score.readouts["selected"]
                width = 10 * source_diagonal_scale(identity.source_size_wh)
                pre_hit = near & b_mask[index] & (b_err[index] < width)
                post_hit = near & a_mask[index] & (a_err[index] < width)
                counts["loess_new_matches"] += int((~pre_hit & post_hit).sum())
                counts["loess_lost_matches"] += int((pre_hit & ~post_hit).sum())
                counts["lower_rank_matches_before_loess"] += int(
                    ((trace.rank > 1) & pre_hit).sum()
                )
                counts["lower_rank_matches_after_loess"] += int(
                    ((trace.rank > 1) & post_hit).sum()
                )
                counts["lower_rank_wrong_after_loess"] += int(
                    ((trace.rank > 1) & near & a_mask[index] & ~post_hit).sum()
                )
            is_turn = trace.reason == SelectionReason.TRACKLET_TURN
            for name, window in event_windows.items():
                counts[f"tracklet_turn_{name}"] += int((is_turn & window).sum())
    shifts = np.concatenate(selected_shifts) if selected_shifts else np.empty(0)
    return {
        "reasons": dict(reasons),
        "counts": dict(counts),
        "loess_displacement_median_p95_source_px": np.percentile(
            shifts, [50, 95]
        ).tolist()
        if len(shifts)
        else None,
    }
