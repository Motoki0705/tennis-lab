"""Evaluate persisted detector-window points on the synchronized source timeline."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.tennis_scene.analytics.point_outcome.auto_score import SCORE_EVIDENCE
from src.tennis_scene.analytics.point_outcome.evaluation import (
    _absolute_quantiles,
    _accuracy,
    _confusion,
    _ratio,
)
from src.tennis_scene.analytics.point_outcome.stored import (
    SERVE_MATCH_WINDOW_S,
    match_serves,
    read_persisted_run,
)
from src.utils.checksum import dual_sha256
from src.utils.io import load_json, write_json_atomic

MATCH_IOU_MIN = 0.1
WINDOW_COVER_LEAD_S = 0.5
C3_BASELINES = {
    "oracle_clip": (
        "evaluation-oracle.json",
        "e969de0dc71a9333685bcb23c9a8c5da3eae7ac78787d471fca6477e574a4458",
    ),
    "observed": (
        "evaluation-observed.json",
        "b88fdf1b2aba2d46558062d5ca99ae7c86574e72e5bbe7bbc39c8154e7a23f1a",
    ),
}


def known(value):
    return None if value in ("unknown", "undetermined", 0) else value


def time_at(row, frame):
    return None if frame is None else row["global_start_sec"] + frame / row["fps"]


def match_points(oracle, predicted):
    iou = np.zeros((len(oracle), len(predicted)))
    for i, ref in enumerate(oracle):
        for j, actual in enumerate(predicted):
            a, b = ref["interval"]
            c, d = actual["interval"]
            iou[i, j] = max(0, min(b, d) - max(a, c)) / (max(b, d) - min(a, c))
    allowed = iou >= MATCH_IOU_MIN
    # One feasible pair outweighs the sum of every feasible pair's IoU.
    weights = np.where(allowed, 1 + iou / (1 + len(oracle)), 0.0)
    left, right = linear_sum_assignment(weights, maximize=True)
    return {
        int(i): (int(j), float(iou[i, j]))
        for i, j in zip(left, right, strict=True)
        if allowed[i, j]
    }


def summarize(points, attempts, *, detector_windows=False):
    outcomes_to_score = ["server_side", "terminal_cause", "winner_team"]
    if detector_windows:
        outcomes_to_score.append("winner_side")
    outcomes = {
        key: _accuracy([(row[key][0], row[key][1]) for row in points])
        for key in outcomes_to_score
    }
    if detector_windows:
        outcomes["covered_by_window"] = sum(p["covered_by_window"] for p in points)
    serve_results = [
        tuple(row["result"]) for row in attempts if row["result"][1] is not None
    ]
    outcomes.update(
        {
            "oracle_clips": len(points),
            "matched_points": sum(p["predicted"] is not None for p in points),
            "opening_serve": {
                "reference_count": sum(
                    p["reference_opening_sec"] is not None for p in points
                ),
                "matched": sum(p["opening_serve_matched"] for p in points),
                "abs_error_sec": _absolute_quantiles(
                    [
                        p["opening_error_sec"]
                        for p in points
                        if p["opening_serve_matched"]
                    ]
                ),
            },
            "attempts": {
                "reference_count": len(attempts),
                "matched": sum(a["predicted_time_sec"] is not None for a in attempts),
                "number": _accuracy([tuple(a["number"]) for a in attempts]),
                "result": _accuracy(serve_results),
                "result_by_label": {
                    k: _confusion(serve_results, k) for k in ("in", "fault", "let")
                },
                "fault_cause": _accuracy(
                    [
                        tuple(a["fault_cause"])
                        for a in attempts
                        if a["result"][1] == "fault"
                    ]
                ),
            },
        }
    )
    for end in ("start", "end"):
        values = [
            row[f"{end}_error_sec"]
            for row in points
            if row[f"{end}_error_sec"] is not None
        ]
        outcomes[f"{end}_boundary"] = {
            "paired": len(values),
            "absolute_error_sec": _absolute_quantiles(values),
        }
    return outcomes


def with_prediction_counts(summary, point_count, attempt_count):
    summary["predicted_points"] = point_count
    summary["extra_points"] = point_count - summary["matched_points"]
    summary["missed_points"] = summary["oracle_clips"] - summary["matched_points"]
    attempts = summary["attempts"]
    attempts["predicted_count"] = attempt_count
    attempts["precision"] = _ratio(attempts["matched"], attempt_count)
    attempts["recall"] = _ratio(attempts["matched"], attempts["reference_count"])
    return summary


def load_c3_baseline(directory, mode, reference):
    filename, pin = C3_BASELINES[mode]
    path = directory / filename
    if dual_sha256(path) != pin:
        raise ValueError(f"Unexpected reviewed C3 {mode} evaluation: {path}")
    report = load_json(path)
    if (
        report["boundaries"] != mode
        or report["terminal_gt_sha256"] != reference["terminal_gt_sha256"]
        or report["serve_match_window_s"] != SERVE_MATCH_WINDOW_S
    ):
        raise ValueError(f"C3 {mode} uses a different evaluation contract")
    rows = {row["clip_id"]: row for row in report["rows"]}
    for row in reference["clips"]:
        if any(
            row[key] != rows[row["clip_id"]][key]
            for key in ("reference_opening_frame", "reference_terminal_frame", "split")
        ):
            raise ValueError(f"C3 {mode} disagrees with the frozen coverage reference")
    return rows


def c3_team_grade(grade):
    if grade == "reference_missing":
        return None, None
    if grade == "side_undecided" or grade.startswith("team_unresolved:"):
        return None, True
    if grade in ("correct", "pair_mapping_wrong", "team_wrong"):
        return grade == "correct", True
    raise ValueError(f"C3 {grade} requires raw team decisions to score the subset")


def c3_summary(sample, by_clip):
    points, attempts = [], []
    point_count = attempt_count = 0
    for ref in sample:
        row = by_clip[ref["clip_id"]]
        point_count += row["point_count"]
        attempt_count += row["predicted_attempt_count"]
        bounds = row["primary_bounds"]
        opening = row["reference_opening_frame"]
        terminal = row["reference_terminal_frame"]
        first_serve = row["predicted_opening_frame"]
        fps = ref["fps"]
        error = (
            (first_serve - opening) / fps
            if None not in (first_serve, opening)
            else None
        )
        points.append(
            {
                "predicted": row["primary_point_key"],
                "start_error_sec": (bounds[0] - opening) / fps
                if bounds is not None and opening is not None
                else None,
                "end_error_sec": (bounds[1] - terminal) / fps
                if bounds is not None and terminal is not None
                else None,
                "reference_opening_sec": time_at(ref, opening),
                "opening_error_sec": error,
                "opening_serve_matched": error is not None
                and abs(error) <= SERVE_MATCH_WINDOW_S,
                "server_side": tuple(map(known, row["server_side"])),
                "terminal_cause": tuple(map(known, row["terminal_cause"])),
                "winner_team": c3_team_grade(row["winner_team"]),
            }
        )
        for attempt in row["attempts"]:
            actual = attempt["predicted"]
            attempts.append(
                {
                    "predicted_time_sec": time_at(ref, attempt["predicted_frame"]),
                    **{
                        key: (
                            known(actual[index]) if actual is not None else None,
                            known(attempt["reference"][index]),
                        )
                        for key, index in (
                            ("number", 0),
                            ("result", 2),
                            ("fault_cause", 3),
                        )
                    },
                }
            )
    return with_prediction_counts(
        summarize(points, attempts), point_count, attempt_count
    )


def score_diagnostics(records, metrics):
    [ingest] = records["ingest_runs"]
    settings = ingest["summary_json"][SCORE_EVIDENCE]
    if settings["estimator_version"] != "analytics.auto_score.v4":
        raise ValueError("The pilot requires the reviewed C4 score ledger")
    clips = {clip["id"]: clip for clip in records["clips"]}
    rows = []
    populated = set()
    for point in records["points"]:
        clip = clips[point["clip_id"]]
        populated.add(clip["id"])
        rows.append(
            {
                "clip_id": clip["clip_id"],
                "point_key": point["point_key"],
                "frame": point["start_frame"],
                "global_sec": time_at(clip, point["start_frame"]),
                "hold_reason": point["evidence_json"][SCORE_EVIDENCE]["hold_reason"],
            }
        )
    for clip_id in clips.keys() - populated:
        clip = clips[clip_id]
        rows.append(
            {
                "clip_id": clip["clip_id"],
                "point_key": None,
                "frame": None,
                "global_sec": clip["global_start_sec"],
                "hold_reason": clip["metadata_json"][SCORE_EVIDENCE]["hold_reason"],
            }
        )
    rows.sort(key=lambda row: (row["global_sec"], row["clip_id"]))
    interrupted = "score_chain_interrupted"
    cells = [
        cell
        for cell in metrics["metric_snapshots"]
        if cell["metric_id"].startswith(("game.", "score."))
    ]
    return {
        "estimator_version": settings["estimator_version"],
        "first_stop": next(
            (row for row in rows if row["hold_reason"] not in (None, interrupted)), None
        ),
        "interrupted_points": sum(
            row["hold_reason"] == interrupted and row["point_key"] is not None
            for row in rows
        ),
        "interrupted_empty_windows": sum(
            row["hold_reason"] == interrupted and row["point_key"] is None
            for row in rows
        ),
        "by_hold_reason": dict(
            Counter(
                row["hold_reason"] for row in rows if row["hold_reason"] is not None
            )
        ),
        "point_status": dict(
            Counter(point["score_status"] for point in records["points"])
        ),
        "cells": len(cells),
        "cells_by_estimate_kind": dict(
            Counter(cell["estimate_kind"] for cell in cells)
        ),
        "cells_by_status": dict(Counter(cell["status"] for cell in cells)),
        "timeline": rows,
    }


def score(args):
    reference = load_json(args.reference)
    windows = load_json(args.windows)
    records = load_json(args.auto)
    run = read_persisted_run(records)
    if run.boundaries != "observed" or run.manifest_sha256 != args.manifest_sha256:
        raise ValueError("Need a pinned persisted run with detector window boundaries")
    if dual_sha256(args.terminal_gt) != reference["terminal_gt_sha256"]:
        raise ValueError("Reference terminal ground truth differs from C3")
    baselines = {
        mode: load_c3_baseline(args.c3_reference_dir, mode, reference)
        for mode in C3_BASELINES
    }
    c3 = baselines["oracle_clip"]
    gt = {p["clip_id"]: p for p in load_json(args.terminal_gt)["points"]}
    left, right = windows["range_sec"]
    oracle = []
    for row in reference["clips"]:
        clip_id = row["clip_id"]
        if not left <= row["global_start_sec"] < row["global_end_sec"] <= right:
            continue
        opening = time_at(row, row["reference_opening_frame"])
        terminal = time_at(row, row["reference_terminal_frame"])
        span = (
            opening if opening is not None else row["global_start_sec"],
            terminal if terminal is not None else row["global_end_sec"],
        )
        oracle.append(
            {
                **row,
                "opening": opening,
                "terminal": terminal,
                "interval": span,
                "truth": gt[clip_id],
                "attempts": c3[clip_id]["attempts"],
                "server_side": c3[clip_id]["server_side"][1],
            }
        )

    clips = {row["clip_id"]: row for row in records["clips"]}
    predicted = []
    for clip_id, clip in run.clips.items():
        row = clips[clip_id]
        for p in clip.points:
            predicted.append(
                {
                    "clip_id": clip_id,
                    "point_key": p.point_key,
                    "point": p,
                    "interval": (
                        time_at(row, p.start_frame),
                        time_at(row, p.end_frame + 1),
                    ),
                    "end": time_at(row, p.end_frame),
                    "attempts": [
                        (time_at(row, a.frame), a.attempt) for a in p.attempts
                    ],
                }
            )
    predicted.sort(key=lambda r: (r["interval"][0], r["clip_id"], r["point_key"]))
    assignments = match_points(oracle, predicted)
    points, attempts = [], []
    for i, ref in enumerate(oracle):
        a = predicted[assignments[i][0]] if i in assignments else None
        point = a["point"] if a else None
        p_attempts = a["attempts"] if a else []
        opening, terminal = ref["opening"], ref["terminal"]
        actual_open = p_attempts[0][0] if p_attempts else None
        err = (
            actual_open - opening
            if actual_open is not None and opening is not None
            else None
        )
        cover = any(
            w["start_sec"] <= ref["interval"][0] - WINDOW_COVER_LEAD_S
            and w["end_sec"] >= ref["interval"][1]
            for w in windows["windows"]
        )
        outcomes = ref["truth"]
        points.append(
            {
                "clip_id": ref["clip_id"],
                "split": ref["split"],
                "covered_by_window": cover,
                "predicted": [a["clip_id"], a["point_key"]] if a else None,
                "iou": assignments[i][1] if a else None,
                "start_error_sec": a["interval"][0] - opening
                if a and opening is not None
                else None,
                "end_error_sec": a["end"] - terminal
                if a and terminal is not None
                else None,
                "reference_opening_sec": opening,
                "opening_error_sec": err,
                "opening_serve_matched": err is not None
                and abs(err) <= SERVE_MATCH_WINDOW_S,
                "server_side": [
                    point.outcome.server_side if point else None,
                    known(ref["server_side"]),
                ],
                "terminal_cause": [
                    known(point.outcome.terminal_cause) if point else None,
                    known(outcomes["terminal_cause"]),
                ],
                "winner_side": [
                    point.outcome.winner_side if point else None,
                    known(outcomes["winner_side"]),
                ],
                "winner_team": [
                    point.winner_team if point else None,
                    known(outcomes["winner_team"]),
                ],
                "confidence": outcomes["confidence"],
            }
        )
        r_attempts = [time_at(ref, r["reference_frame"]) for r in ref["attempts"]]
        # Microsecond units preserve the FPS-independent C3 time tolerance.
        ref_ticks = [None if t is None else round(t * 1_000_000) for t in r_attempts]
        pred_ticks = [round(t * 1_000_000) for t, _ in p_attempts]
        paired = match_serves(
            ref_ticks, pred_ticks, round(SERVE_MATCH_WINDOW_S * 1_000_000)
        )
        for j, row in enumerate(ref["attempts"]):
            time, attempt = p_attempts[paired[j]] if j in paired else (None, None)
            number, _, result, fault = row["reference"]
            attempts.append(
                {
                    "clip_id": ref["clip_id"],
                    "split": ref["split"],
                    "reference_time_sec": r_attempts[j],
                    "predicted_time_sec": time,
                    "number": [
                        known(attempt.serve_number) if attempt else None,
                        known(number),
                    ],
                    "result": [
                        known(attempt.result) if attempt else None,
                        known(result),
                    ],
                    "fault_cause": [attempt.fault_cause if attempt else None, fault],
                    "reference_evidence": row["reference_evidence"],
                }
            )
    overall = with_prediction_counts(
        summarize(points, attempts, detector_windows=True),
        len(predicted),
        sum(len(point["attempts"]) for point in predicted),
    )
    metrics = load_json(args.metrics)
    if metrics["statistics_version"] != "analytics_statistics.v10":
        raise ValueError(
            "The detector-window trial requires the reviewed C4 statistics policy"
        )
    if (
        metrics["mode"] != "auto"
        or metrics["ingest_run_id"] != run.ingest_run_id
        or metrics["manifest_sha256"] != run.manifest_sha256
        or metrics["projects_json_sha256"] is not None
        or metrics["input_policy"]["oracle_clip_boundaries"]
        or metrics["input_policy"]["outcome_gt"] is not None
    ):
        raise ValueError("Statistics must come from the observed Auto ingest")
    write_json_atomic(
        args.output,
        {
            "schema": "detector_window_evaluation_v2",
            "auto_manifest_sha256": run.manifest_sha256,
            "c3_same_sample": {
                mode: {
                    "evaluation_sha256": C3_BASELINES[mode][1],
                    "overall": c3_summary(oracle, rows),
                }
                for mode, rows in baselines.items()
            },
            "coverage_reference_sha256": dual_sha256(args.reference),
            "coverage_window_fraction": windows["window_fraction"],
            "point_match_min_iou": MATCH_IOU_MIN,
            "serve_match_window_s": SERVE_MATCH_WINDOW_S,
            "overall": overall,
            "by_split": {
                split: summarize(
                    [r for r in points if r["split"] == split],
                    [r for r in attempts if r["split"] == split],
                    detector_windows=True,
                )
                for split in ("train", "val", "test")
            },
            "unmatched_predictions": [
                {
                    "clip_id": p["clip_id"],
                    "point_key": p["point_key"],
                    "interval": p["interval"],
                }
                for j, p in enumerate(predicted)
                if j not in {a[0] for a in assignments.values()}
            ],
            "points": points,
            "attempts": attempts,
            "score_ledger": score_diagnostics(records, metrics),
            "metrics": {
                "statistics_version": metrics["statistics_version"],
                "cells": len(metrics["metric_snapshots"]),
                "by_estimate_kind": dict(
                    Counter(r["estimate_kind"] for r in metrics["metric_snapshots"])
                ),
            },
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "reference",
        "windows",
        "auto",
        "c3-reference-dir",
        "terminal-gt",
        "metrics",
        "output",
    ):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--manifest-sha256", required=True)
    score(p.parse_args())


if __name__ == "__main__":
    main()
