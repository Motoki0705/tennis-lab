"""Native-pixel 2D, fixed-denominator LOCO and paired clip scoring."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.pipeline.observation_types import inside_image
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.utils.physics.ball.events import event_detection_report, match_event_offsets

from .contracts import readonly_arrays
from .loco import FixedCourtGeometry, LocoRun, ModelEvidence
from .loco_geometry import GeometryClip, GeometryInventory
from .loco_reference import (
    EVENT_KINDS,
    EVENT_RADIUS_FRAMES,
    Ball2DReference,
    EventReference,
)
from .scoring import distribution

MATCH_PX = 4.0  # BallDetectionMetrics default, strictly less in original pixels.
GROSS_FHD_PX = (10, 20, 40)
LOCO_FAILURE_FHD_PX = 20


def _ratio(count: int, total: int) -> float | None:
    return count / total if total else None


def _errors(values: NDArray[np.float64]) -> dict[str, Any]:
    return {
        **distribution(values),
        "p95": float(np.percentile(values, 95)) if len(values) else None,
    }


def _detection_rates(counts: Mapping[str, int]) -> dict[str, Any]:
    return {
        "precision": _ratio(counts["tp"], counts["outputs"]),
        "recall": _ratio(counts["tp"], counts["positives"]),
        "f1": _ratio(2 * counts["tp"], counts["outputs"] + counts["positives"]),
        "output_rate": _ratio(counts["outputs_all"], counts["camera_frames"]),
        "scored_output_rate": _ratio(counts["outputs"], counts["eligible"]),
        "present_missing_rate": _ratio(counts["present_missing"], counts["positives"]),
        "recovery_rate": _ratio(counts["recovered"], counts["raw_wrong_present"]),
        "false_rejection_rate": _ratio(counts["false_rejected"], counts["raw_correct"]),
        "regression_rate": _ratio(counts["regressed"], counts["raw_correct"]),
    }


def _gross(
    error: NDArray[np.float64], measured: NDArray[np.bool_], scale: float
) -> dict[int, Any]:
    measured_count = int(measured.sum())
    result = {}
    for threshold in GROSS_FHD_PX:
        mask = measured & (error > threshold * scale)
        prev = np.pad(mask[:, :-1], ((0, 0), (1, 0)))
        following = np.pad(mask[:, 1:], ((0, 0), (0, 1)))
        isolated = mask & ~prev & ~following
        count, single = int(mask.sum()), int(isolated.sum())
        result[threshold] = {
            "source_threshold_px": threshold * scale,
            "count": count,
            "measured": measured_count,
            "rate": _ratio(count, measured_count),
            "single_frames": single,
            "continuous_frames": count - single,
            "single_runs": single,
            "continuous_runs": int((mask & ~prev & following).sum()),
        }
    return result


def _score_2d(
    error: NDArray[np.float64],
    selected: NDArray[np.bool_],
    out_of_frame: NDArray[np.bool_],
    raw_selected: NDArray[np.bool_],
    raw_error: NDArray[np.float64],
    present: NDArray[np.bool_],
    absent: NDArray[np.bool_],
    included: NDArray[np.bool_],
    scale: float,
) -> dict[str, Any]:
    measured = present & selected
    hit = measured & (error < MATCH_PX)
    raw_hit = present & raw_selected & (raw_error < MATCH_PX)
    raw_wrong = present & raw_selected & ~raw_hit
    tp, outputs, positives = (
        int(hit.sum()),
        int((selected & (present | absent)).sum()),
        int(present.sum()),
    )
    counts = {
        "tp": tp,
        "fp": outputs - tp,
        "fn": positives - tp,
        "eligible": int((present | absent).sum()),
        "outputs": outputs,
        "positives": positives,
        "camera_frames": present.shape[0] * int(included.sum()),
        "outputs_all": int((selected & included).sum()),
        "out_of_frame": int((out_of_frame & included).sum()),
        "present_missing": int((present & ~selected).sum()),
        "raw_wrong_present": int(raw_wrong.sum()),
        "raw_correct": int(raw_hit.sum()),
        "recovered": int((raw_wrong & hit).sum()),
        "false_rejected": int((raw_hit & ~selected).sum()),
        "regressed": int((raw_hit & selected & ~hit).sum()),
    }
    return {
        **counts,
        **_detection_rates(counts),
        "distance_px": _errors(error[measured]),
        "gross_error": _gross(error, measured, scale),
    }


def _oracle(
    evidence: ModelEvidence,
    reference: Ball2DReference,
    present: NDArray[np.bool_],
    raw_valid: NDArray[np.bool_],
    raw_error: NDArray[np.float64],
) -> dict[str, Any]:
    raw_hit = raw_valid & (raw_error < MATCH_PX)
    raw_wrong = present & raw_valid & ~raw_hit
    # Missing candidate columns are unmeasured; an explicit set of eight invalid slots is a miss.
    hits = {
        name: 0
        for name in (
            "top1_before",
            "top8_before",
            "top8_after",
            "raw_wrong_top8_before",
            "raw_wrong_top8_after",
        )
    }
    totals = dict.fromkeys(hits, 0)
    for i, view in enumerate(evidence.views):
        pool = view.candidates
        if pool is None:
            continue
        within = (
            np.linalg.norm(
                pool.uv_px.astype(np.float64) - reference.uv_px[i, :, None], axis=-1
            )
            < MATCH_PX
        )
        known = present[i]
        totals["top1_before"] += int(known.sum())
        hits["top1_before"] += int((known & within[:, 0] & pool.available[:, 0]).sum())
        if pool.available.shape[1] != 8:
            continue
        for suffix, mask in (("before", pool.available), ("after", pool.eligible)):
            any_hit = (within & mask).any(axis=1)
            for name, include in (
                (f"top8_{suffix}", known),
                (f"raw_wrong_top8_{suffix}", raw_wrong[i]),
            ):
                totals[name] += int(include.sum())
                hits[name] += int((include & any_hit).sum())
    hits["top1_after"], totals["top1_after"] = (
        int((present & raw_hit).sum()),
        int(present.sum()),
    )
    return {
        name: {
            "hits": hits[name],
            "eligible": totals[name],
            "rate": _ratio(hits[name], totals[name]),
        }
        for name in totals
    }


def _score_3d(
    error: NDArray[np.float64],
    valid_3d: NDArray[np.bool_],
    present: NDArray[np.bool_],
    threshold: float,
) -> dict[str, Any]:
    eligible = int(present.sum())
    projected = present & np.isfinite(error)
    missing = int((present & ~valid_3d).sum())
    invalid = int((present & valid_3d & ~projected).sum())
    high = int((projected & (error > threshold)).sum())
    failed = missing + invalid + high
    return {
        "eligible": eligible,
        "projected": int(projected.sum()),
        "coverage": _ratio(int(projected.sum()), eligible),
        "no_3d": missing,
        "invalid_projection": invalid,
        "above_threshold": high,
        "failures": failed,
        "failure_rate": _ratio(failed, eligible),
        "threshold_px": threshold,
        "error_px": _errors(error[projected]),
    }


@dataclass(frozen=True)
class ClipScore:
    """A same-clip scoring receipt plus camera/frame samples for paired analysis."""

    run: LocoRun
    reference: Ball2DReference
    events: EventReference | None
    loco_error_px: NDArray[np.float64]  # held-out camera x frame, NaN when unavailable
    readouts: Mapping[str, tuple[NDArray[np.float64], NDArray[np.bool_]]]
    report: dict[str, Any]


def score_loco(
    geometry: FixedCourtGeometry,
    evidence: ModelEvidence,
    run: LocoRun,
    reference: Ball2DReference,
    events: EventReference | None = None,
) -> ClipScore:
    """Score the all-view 2D readouts and held-out projection on independent masks."""
    identity = geometry.identity
    if (
        run.identity != identity
        or evidence.manifest.identity != identity
        or reference.identity != identity
        or (events is not None and events.identity != identity)
        or run.geometry_sha256 != geometry.sha256
        or run.evidence_sha256 != evidence.manifest_sha256
        or run.checkpoint_sha256 != evidence.manifest.checkpoint_sha256
    ):
        raise ValueError(
            "Geometry, evidence, prediction and scoring video/pins must agree"
        )
    for fold in run.folds:
        expected = {
            c: evidence.manifest.camera_sha256[c] for c in fold.result.camera_ids
        }
        if fold.input_camera_sha256 != expected:
            raise ValueError("Fold camera evidence digests disagree")
    scale = math.hypot(*identity.source_size_wh) / math.hypot(1920, 1080)
    threshold = LOCO_FAILURE_FHD_PX * scale
    full = run.folds[0]
    selected = np.stack([row.observed for row in full.selected])
    readout_uv = {
        "raw": (
            np.stack([row.raw_uv_px for row in evidence.views]),
            np.stack([row.raw_valid for row in evidence.views]),
        ),
        "selected": (np.stack([row.uv_px for row in full.selected]), selected),
    }
    before_loess = [
        row.before_loess_uv_px
        for row in full.selected
        if row.before_loess_uv_px is not None
    ]
    if before_loess:
        if len(before_loess) != len(full.selected):
            raise ValueError(
                "Before-LOESS readout must cover all cameras when supplied"
            )
        readout_uv["before_loess"] = (np.stack(before_loess), selected)

    readouts = {}
    out_of_frame = {}
    for name, (pixels, observed) in readout_uv.items():
        inside = inside_image(pixels, identity.source_size_wh)
        readouts[name] = (
            np.linalg.norm(pixels - reference.uv_px, axis=-1),
            observed & inside,
        )
        out_of_frame[name] = observed & ~inside
    raw_error, raw_valid = readouts["raw"]
    loco_error = np.full(raw_valid.shape, np.nan, np.float64)
    fold_valid = np.stack([fold.result.valid for fold in run.folds[1:]])
    for i, (camera, fold) in enumerate(
        zip(geometry.cameras, run.folds[1:], strict=True)
    ):
        uv, front = camera.project(fold.result.positions)
        valid = fold.result.valid & front & inside_image(uv, identity.source_size_wh)
        loco_error[i, valid] = np.linalg.norm(
            uv[valid] - reference.uv_px[i, valid], axis=-1
        )
    readonly_arrays((loco_error, readouts))
    scopes = {
        "all_frames": np.ones(identity.num_frames, bool),
        **(events.windows() if events is not None else {}),
    }
    strata = {}
    for name, mask in reference.present.items():
        by_scope = {}
        for scope, included in scopes.items():
            present = mask & included
            absent = reference.confirmed_absent & included
            by_scope[scope] = {
                "reference_present": int(present.sum()),
                "confirmed_absent": int(absent.sum()),
                "readouts_2d": {
                    key: _score_2d(
                        error,
                        observed,
                        out_of_frame[key],
                        raw_valid,
                        raw_error,
                        present,
                        absent,
                        included,
                        scale,
                    )
                    for key, (error, observed) in readouts.items()
                },
                "loco": _score_3d(loco_error, fold_valid, present, threshold),
                "loco_by_camera": {
                    camera: _score_3d(
                        loco_error[i : i + 1],
                        fold_valid[i : i + 1],
                        present[i : i + 1],
                        threshold,
                    )
                    for i, camera in enumerate(identity.camera_ids)
                },
            }
        strata[name] = {
            "scopes": by_scope,
            "candidate_oracle": _oracle(
                evidence, reference, mask, raw_valid, raw_error
            ),
        }
    n_valid = int(full.result.valid.sum())
    report = {
        "clip_id": identity.clip_id,
        "method": run.method,
        "source_size_wh": identity.source_size_wh,
        "fps": identity.fps,
        "match_px_strict_below": MATCH_PX,
        "gross_thresholds_fhd_px_strict_above": GROSS_FHD_PX,
        "event_radius_frames": EVENT_RADIUS_FRAMES,
        "reference": reference.source,
        "reference_sha256": reference.sha256,
        "event_reference_sha256": events.sha256 if events is not None else None,
        "geometry_sha256": run.geometry_sha256,
        "evidence_sha256": run.evidence_sha256,
        "checkpoint_sha256": run.checkpoint_sha256,
        "all_view_3d": {
            "frames": identity.num_frames,
            "valid": n_valid,
            "rate": _ratio(n_valid, identity.num_frames),
        },
        "timing": {
            "all_views_wall_seconds": full.elapsed_seconds,
            "all_views_cpu_seconds": full.cpu_seconds,
            "all_views_cpu_ms_per_frame": 1000 * full.cpu_seconds / identity.num_frames,
            "loco_wall_seconds": {
                fold.held_out: fold.elapsed_seconds for fold in run.folds[1:]
            },
            "loco_cpu_seconds": {
                fold.held_out: fold.cpu_seconds for fold in run.folds[1:]
            },
        },
        "strata": strata,
    }
    return ClipScore(run, reference, events, loco_error, readouts, report)


def _split_members(inventory: GeometryInventory, split: str) -> dict[str, GeometryClip]:
    if split not in ("train", "val", "test"):
        raise ValueError("Choose a declared clip split")
    return {
        clip: entry for clip, entry in inventory.clips.items() if entry.split == split
    }


def _cohort_by_clip(
    scores: Sequence[ClipScore],
    members: Mapping[str, GeometryClip],
) -> dict[str, ClipScore]:
    expected = {
        clip: entry.geometry.sha256
        for clip, entry in members.items()
        if entry.geometry is not None
    }
    by_clip = {score.run.identity.clip_id: score for score in scores}
    actual = {clip: score.run.geometry_sha256 for clip, score in by_clip.items()}
    if len(by_clip) != len(scores) or actual != expected:
        raise ValueError(
            "Cohort must include each geometry-qualified clip in the fixed split "
            "once with its pinned geometry"
        )
    identities = {
        (
            score.run.method,
            score.run.code_commit,
            document_digest(score.run.method_config),
            score.run.checkpoint_sha256,
            score.reference.source,
            tuple(sorted(score.readouts)),
        )
        for score in scores
    }
    if len(identities) > 1:
        raise ValueError(
            "A cohort must use common method settings, detector and reference type"
        )
    return by_clip


def summarize_cohort(
    scores: Sequence[ClipScore],
    inventory: GeometryInventory,
    *,
    split: str,
    stratum: str = "observed",
    scope: str = "all_frames",
) -> dict[str, Any]:
    """Pool counts and distances over a fixed split, carrying common geometry failures."""
    members = _split_members(inventory, split)
    cohort = _cohort_by_clip(scores, members)

    loco_distances: list[NDArray[np.float64]] = []
    readout_distances: dict[str, list[NDArray[np.float64]]] = {}
    oracle: dict[str, dict[str, int]] = {}
    loco_counts = dict.fromkeys(
        (
            "eligible",
            "projected",
            "no_3d",
            "invalid_projection",
            "above_threshold",
            "failures",
        ),
        0,
    )
    readout_counts: dict[str, dict[str, int]] = {}
    gross: dict[str, dict[int, dict[str, int]]] = {}
    for score in cohort.values():
        region = score.report["strata"][stratum]["scopes"][scope]
        present = score.reference.present[stratum]
        if scope != "all_frames":
            assert score.events is not None
            present = present & score.events.windows()[scope]
        finite = present & np.isfinite(score.loco_error_px)
        loco_distances.append(score.loco_error_px[finite])
        for key in loco_counts:
            loco_counts[key] += region["loco"][key]
        for name, (error, emitted) in score.readouts.items():
            readout_distances.setdefault(name, []).append(error[present & emitted])
            counts = readout_counts.setdefault(name, {})
            for key, value in region["readouts_2d"][name].items():
                if type(value) is int:
                    counts[key] = counts.get(key, 0) + value
            for threshold, data in region["readouts_2d"][name]["gross_error"].items():
                bucket = gross.setdefault(name, {}).setdefault(threshold, {})
                for key, value in data.items():
                    if type(value) is int:
                        bucket[key] = bucket.get(key, 0) + value
        if scope == "all_frames":
            for name, data in score.report["strata"][stratum][
                "candidate_oracle"
            ].items():
                bucket = oracle.setdefault(name, {"hits": 0, "eligible": 0})
                for key in bucket:
                    bucket[key] += data[key]
    all_frames = sum(s.run.identity.num_frames for s in cohort.values())
    valid = sum(s.report["all_view_3d"]["valid"] for s in cohort.values())
    return {
        "split": split,
        "stratum": stratum,
        "scope": scope,
        "total_clips": len(members),
        "qualified_clips": len(cohort),
        "geometry_failures": {
            clip: entry.failure for clip, entry in members.items() if entry.failure
        },
        "loco": {
            **loco_counts,
            "coverage": _ratio(loco_counts["projected"], loco_counts["eligible"]),
            "failure_rate": _ratio(loco_counts["failures"], loco_counts["eligible"]),
            "error_px": _errors(
                np.concatenate(loco_distances) if loco_distances else np.empty(0)
            ),
        },
        "readouts_2d": {
            name: {
                **counts,
                **_detection_rates(counts),
                "distance_px": _errors(np.concatenate(readout_distances[name])),
                "gross_error": {
                    threshold: {
                        **bucket,
                        "rate": _ratio(bucket["count"], bucket["measured"]),
                    }
                    for threshold, bucket in gross[name].items()
                },
            }
            for name, counts in readout_counts.items()
        },
        "candidate_oracle": {
            name: {**bucket, "rate": _ratio(bucket["hits"], bucket["eligible"])}
            for name, bucket in oracle.items()
        },
        "all_view_3d": {
            "frames": all_frames,
            "valid": valid,
            "rate": _ratio(valid, all_frames),
        },
    }


def _pairs(
    baseline: Sequence[ClipScore],
    candidate: Sequence[ClipScore],
    inventory: GeometryInventory,
    *,
    split: str,
) -> list[tuple[ClipScore, ClipScore]]:
    members = _split_members(inventory, split)
    left = _cohort_by_clip(baseline, members)
    right = _cohort_by_clip(candidate, members)
    pairs = []
    for clip, a in sorted(left.items()):
        b = right[clip]
        if (
            a.run.identity != b.run.identity
            or a.run.evidence_sha256 != b.run.evidence_sha256
            or a.run.checkpoint_sha256 != b.run.checkpoint_sha256
            or a.reference.sha256 != b.reference.sha256
            or a.reference.source != b.reference.source
            or (a.events.sha256 if a.events else None)
            != (b.events.sha256 if b.events else None)
        ):
            raise ValueError(
                f"Paired cohorts disagree on fixed input or scoring identities: {clip}"
            )
        pairs.append((a, b))
    return pairs


def paired_loco_summary(
    baseline: Sequence[ClipScore],
    candidate: Sequence[ClipScore],
    inventory: GeometryInventory,
    *,
    split: str,
    stratum: str = "observed",
    scope: str = "all_frames",
) -> dict[str, Any]:
    """Compare held-out projection errors on a complete geometry-qualified split."""
    pairs = _pairs(baseline, candidate, inventory, split=split)
    values: dict[str, tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]] = {
        name: ([], []) for name in ("common", "recovered", "lost")
    }
    eligible = gained = lost = 0
    for a, b in pairs:
        present = a.reference.present[stratum]
        if scope != "all_frames":
            if a.events is None:
                raise ValueError("Event scopes require an event reference")
            present = present & a.events.windows()[scope]
        left, right = a.loco_error_px, b.loco_error_px
        lvalid, rvalid = present & np.isfinite(left), present & np.isfinite(right)
        threshold = (
            LOCO_FAILURE_FHD_PX
            * math.hypot(*a.run.identity.source_size_wh)
            / math.hypot(1920, 1080)
        )
        lsuccess, rsuccess = lvalid & (left <= threshold), rvalid & (right <= threshold)
        eligible += int(present.sum())
        gained += int((~lsuccess & rsuccess).sum())
        lost += int((lsuccess & ~rsuccess).sum())
        for cohort, mask in (
            ("common", lvalid & rvalid),
            ("recovered", ~lvalid & rvalid),
            ("lost", lvalid & ~rvalid),
        ):
            a_values, b_values = values[cohort]
            a_values.append(left[mask & lvalid])
            b_values.append(right[mask & rvalid])
    result = {}
    for name, (a_values, b_values) in values.items():
        left = np.concatenate(a_values) if a_values else np.empty(0)
        right = np.concatenate(b_values) if b_values else np.empty(0)
        result[name] = {
            "count": max(len(left), len(right)),
            "baseline_px": _errors(left),
            "candidate_px": _errors(right),
        }
    return {
        "split": split,
        "stratum": stratum,
        "scope": scope,
        "eligible": eligible,
        **result,
        "failure_to_success": gained,
        "success_to_failure": lost,
    }


def paired_bootstrap(
    baseline: Sequence[ClipScore],
    candidate: Sequence[ClipScore],
    inventory: GeometryInventory,
    *,
    split: str,
    resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired clip resampling of pooled observed F1, LOCO failure and coverage deltas."""
    if resamples < 1:
        raise ValueError("A bootstrap requires at least one resample")
    pairs = _pairs(baseline, candidate, inventory, split=split)
    n = len(pairs)
    sampled = (
        np.random.default_rng(seed).integers(n, size=(resamples, n)) if n else None
    )
    metrics: dict[str, Any] = {}
    getters = {
        "f1_2d": lambda s: (
            2 * s["readouts_2d"]["selected"]["tp"],
            s["readouts_2d"]["selected"]["outputs"]
            + s["readouts_2d"]["selected"]["positives"],
        ),
        "loco_failure_rate": lambda s: (s["loco"]["failures"], s["loco"]["eligible"]),
        "loco_coverage": lambda s: (s["loco"]["projected"], s["loco"]["eligible"]),
    }
    for metric, counts in getters.items():
        if sampled is None:
            metrics[metric] = {"delta": None, "interval_95": None, "valid_resamples": 0}
            continue
        totals = np.asarray(
            [
                [
                    counts(score.report["strata"]["observed"]["scopes"]["all_frames"])
                    for score in pair
                ]
                for pair in pairs
            ],
            dtype=np.int64,
        )
        resampled = totals[sampled].sum(axis=1)
        usable = (resampled[:, :, 1] > 0).all(axis=1)
        rates = resampled[usable, :, 0] / resampled[usable, :, 1]
        delta = rates[:, 1] - rates[:, 0]
        total = totals.sum(axis=0)
        metrics[metric] = {
            "delta": float(total[1, 0] / total[1, 1] - total[0, 0] / total[0, 1])
            if (total[:, 1] > 0).all()
            else None,
            "interval_95": np.percentile(delta, [2.5, 97.5]).tolist()
            if len(delta)
            else None,
            "valid_resamples": len(delta),
        }
    return {
        "split": split,
        "clips": n,
        "seed": seed,
        "resamples": resamples,
        "candidate_minus_baseline": metrics,
    }


def score_rule_events(
    predictions: Mapping[str, Mapping[str, NDArray[np.int64]]],
    references: Sequence[EventReference],
) -> dict[str, Any]:
    """Score rule predictions by class at ±2 frames on the annotation coverage."""
    if len({ref.identity.clip_id for ref in references}) != len(references) or set(
        predictions
    ) != {ref.identity.clip_id for ref in references}:
        raise ValueError("Provide one rule event prediction per fixed clip")
    observed: dict[str, list[NDArray[np.int64]]] = {kind: [] for kind in EVENT_KINDS}
    truth: dict[str, list[NDArray[np.int64]]] = {kind: [] for kind in EVENT_KINDS}
    # Reuse the shared optimal one-to-one matcher for both frame and time errors.
    seconds: dict[str, list[float]] = {kind: [] for kind in EVENT_KINDS}
    for ref in references:
        events = predictions[ref.identity.clip_id]
        if set(events) != set(EVENT_KINDS):
            raise ValueError("Expected shot, bounce and net contact rule predictions")
        for kind, predicted in events.items():
            if (
                predicted.ndim != 1
                or predicted.dtype != np.int64
                or np.any((predicted < 0) | (predicted >= ref.identity.num_frames))
                or len(np.unique(predicted)) != len(predicted)
            ):
                raise ValueError("Invalid rule event frame positions")
            frames = ref.frames[kind]
            if not ref.coverage.any():
                continue
            observed[kind].append(predicted[ref.coverage[predicted]])
            truth[kind].append(frames[ref.coverage[frames]])
            offsets = match_event_offsets(observed[kind][-1], truth[kind][-1], 2)
            seconds[kind].extend((offsets / ref.identity.fps).tolist())
    return {
        kind: {
            **event_detection_report(observed[kind], truth[kind], 2),
            "mean_abs_offset_s": float(np.mean(np.abs(seconds[kind])))
            if seconds[kind]
            else None,
            "mean_offset_s": float(np.mean(seconds[kind])) if seconds[kind] else None,
        }
        for kind in EVENT_KINDS
    }
