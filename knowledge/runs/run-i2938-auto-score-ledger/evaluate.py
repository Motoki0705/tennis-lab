"""Compare saved P0 scores with the frozen ledger after running Auto."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from runpy import run_path
from typing import Any

from src.tennis_scene.analytics.point_outcome.auto_score import SCORE_EVIDENCE

from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.export import export_records, write_json
from src.tennis_scene.analytics.ingest.score_adapter import ScoredClip, read_scores
from src.tennis_scene.analytics.ingest.v4_reader import read_v4
from src.tennis_scene.analytics.input_policy import InputPolicy, validate_inputs
from src.tennis_scene.analytics.point_outcome.evaluation import (
    _accuracy,
    _reference_side,
)
from src.tennis_scene.clip_studio.project import count_to_dict
from src.tennis_scene.pipeline.provenance.source_identity import source_commit
from src.utils.configuration import PathResolver, RuntimePathRoots
from src.utils.paths import PROJECT_ROOT

SPLITS = {"train": 47, "val": 11, "test": 11}
Row = dict[str, Any]


def _truth(clip: ScoredClip) -> Row:
    score, after = clip.confirmed, clip.score_after
    if (
        score is None
        or score.before is None
        or after is None
        or clip.match_point_key is None
    ):
        raise ValueError(f"{clip.v4.clip_id}: expected a unique confirmed point")
    winner_side = _reference_side(clip)
    a_side = winner_side if score.winner == "A" or winner_side is None else -winner_side
    return {
        "before": count_to_dict(score.before),
        "after": count_to_dict(after),
        "game_ended": (score.before.games, score.before.sets)
        != (after.games, after.sets),
        "winner_team": score.winner,
        "server_team": score.server,
        "winner_side": winner_side,
        "server_side": a_side if score.server == "A" or a_side is None else -a_side,
        "team_a_court_side": a_side,
    }


def _component_issue(reason: str, seen: Row) -> str:
    if reason == "server_or_winner_conflict":
        if seen["expected_server_team"] != seen["server_team"]:
            return "serve"
        return "winner"
    if reason.startswith(("serve_", "server_", "initial_service_")):
        return "serve"
    if reason.startswith("winner_"):
        return "winner"
    if reason.startswith(("court_side_", "initial_court_side")):
        return "court_end_assignment"
    if reason in {
        "no_point_segment_detected",
        "point_missing",
        "overlapping_clip_point_identity_unresolved",
    }:
        return "point_count_or_identity"
    return reason


def _rows(tables: dict[str, list[Row]], reference: tuple[ScoredClip, ...]) -> list[Row]:
    clips = {row["clip_id"]: row for row in tables["clips"]}
    if clips.keys() != {row.v4.clip_id for row in reference}:
        raise ValueError(
            "The saved Auto run and the confirmed ledger cover different clips"
        )
    by_clip: dict[int, list[Row]] = defaultdict(list)
    for point in tables["points"]:
        by_clip[point["clip_id"]].append(point)

    result = []
    for scored in reference:
        ref = scored.v4
        clip = clips[ref.clip_id]
        if (
            clip["split"],
            clip["fps"],
            clip["num_frames"],
            clip["global_start_sec"],
            clip["global_end_sec"],
        ) != (
            ref.split,
            ref.clip.fps,
            ref.clip.num_frames,
            ref.global_start_sec,
            ref.global_end_sec,
        ):
            raise ValueError(
                f"{ref.clip_id}: timebase or split differs from the reference"
            )
        points = by_clip[clip["id"]]
        if len(points) > 1:
            raise ValueError(
                f"{ref.clip_id}: expected at most one point with oracle boundaries"
            )
        point = points[0] if points else {}
        evidence = point.get("evidence_json", clip["metadata_json"])
        saved = evidence[SCORE_EVIDENCE]
        predicted = {
            "before": point.get("score_before_json"),
            "after": point.get("score_after_json"),
            "score_source": point.get("score_source"),
            "point_key": point.get("point_key"),
            "point_count": len(points),
            "inference_hold": evidence.get("hold_reason")
            if points
            else evidence["point_inference"]["missing_reason"],
            **{
                f"{role}_team": point.get(f"{role}_team")
                for role in ("server", "winner")
            },
            **{
                key: evidence.get(key)
                for key in (
                    "server_side",
                    "server_team_missing_reason",
                    "winner_side",
                    "winner_team_missing_reason",
                )
            },
            **saved,
        }
        # S3's observed end map is also measurable on rows past the score stop.
        side, server = predicted["server_side"], predicted["server_team"]
        predicted["observed_team_a_court_side"] = (
            (side if server == "A" else -side)
            if side is not None and server is not None
            else None
        )
        truth = _truth(scored)
        before_ok, after_ok = (
            predicted["before"] == truth["before"],
            predicted["after"] == truth["after"],
        )
        reason = predicted["hold_reason"]
        if reason:
            divergence = _component_issue(reason, predicted)
        elif not before_ok:
            divergence = "earlier_transition" if result else "initial_score"
        elif not after_ok:
            divergence = (
                "winner"
                if predicted["winner_team"] != truth["winner_team"]
                else "score_transition"
            )
        else:
            divergence = None
        row: Row = {
            "clip_id": ref.clip_id,
            "split": ref.split,
            "start_s": ref.global_start_sec,
            "predicted": predicted,
            "reference": truth,
            "divergence": divergence,
            "components_with_decided_error": [
                name
                for name in ("server_team", "winner_team", "server_side", "winner_side")
                if predicted[name] is not None
                and truth[name] is not None
                and predicted[name] != truth[name]
            ],
        }
        if result:
            previous = result[-1]
            for name, source in (
                ("predicted", "observed_team_a_court_side"),
                ("reference", "team_a_court_side"),
            ):
                first, second = previous[name][source], row[name][source]
                row[name]["end_change"] = (
                    first != second
                    if first is not None and second is not None
                    else None
                )
        else:
            predicted["end_change"] = truth["end_change"] = None
        result.append(row)
    return result


def _summary(rows: list[Row]) -> Row:
    counts = {
        when: {
            (part or "full"): _accuracy(
                [
                    (
                        (row["predicted"][when] or {}).get(part)
                        if part
                        else row["predicted"][when],
                        (row["reference"][when] or {}).get(part)
                        if part
                        else row["reference"][when],
                    )
                    for row in rows
                ]
            )
            for part in (None, "points", "games", "sets")
        }
        for when in ("before", "after")
    }
    holds = Counter(
        row["predicted"]["hold_reason"]
        for row in rows
        if row["predicted"]["hold_reason"]
    )
    stops = [
        {
            "clip_id": row["clip_id"],
            "point_key": row["predicted"]["point_key"],
            "reason": row["predicted"]["hold_reason"],
            "component": row["divergence"],
            "point_inference_hold": row["predicted"]["inference_hold"],
        }
        for row in rows
        if row["predicted"]["hold_reason"] not in (None, "score_chain_interrupted")
    ]
    return {
        "clips": len(rows),
        "count_accuracy": counts,
        "before_with_stop_candidate": _accuracy(
            [
                (
                    row["predicted"]["before"] or row["predicted"]["candidate_before"],
                    row["reference"]["before"],
                )
                for row in rows
            ]
        ),
        "components": {
            name: _accuracy(
                [(row["predicted"][name], row["reference"][name]) for row in rows]
            )
            for name in (
                "winner_team",
                "server_team",
                "winner_side",
                "server_side",
                "end_change",
                "game_ended",
            )
        },
        "stop_count": len(stops),
        "stops": stops,
        "holds": dict(holds),
        "divergence_counts": dict(
            Counter(row["divergence"] for row in rows if row["divergence"])
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--benchmark-sha256", required=True)
    parser.add_argument("--projects", required=True, type=Path)
    parser.add_argument("--projects-sha256", required=True)
    parser.add_argument("--owner-team", type=int, required=True)
    parser.add_argument("--ingest-run", type=int, required=True)
    parser.add_argument("--c3-metrics", required=True, type=Path)
    parser.add_argument("--metrics", required=True, type=Path)
    parser.add_argument("--compare-script", required=True, type=Path)
    args = parser.parse_args()

    auto = json.loads(args.metrics.read_bytes())
    baseline_raw = args.c3_metrics.read_bytes()
    baseline = json.loads(baseline_raw)
    for report, version in (
        (baseline, "analytics_statistics.v8"),
        (auto, "analytics_statistics.v9"),
    ):
        if (
            report["statistics_version"] != version
            or report["mode"] != "auto"
            or report["manifest_sha256"] != auto["manifest_sha256"]
            or report["clips_by_split"] != SPLITS
            or not report["input_policy"]["oracle_clip_boundaries"]
        ):
            raise ValueError(
                "Expected comparable C3 and C4 Auto reports on the fixed split"
            )

    engine = analytics_engine()
    try:
        with engine.connect().execution_options(
            isolation_level="REPEATABLE READ"
        ) as conn:
            tables = export_records(
                conn,
                ingest_run_id=args.ingest_run,
                owner_team_id=args.owner_team,
                include_metric_snapshots=False,
                mode="auto",
            )
    finally:
        engine.dispose()
    [run] = tables["ingest_runs"]
    summary = run["summary_json"]
    if (
        auto["ingest_run_id"] != run["id"]
        or auto["manifest_sha256"] != run["v4_manifest_sha256"]
        or not summary["oracle_clip_boundaries"]
        or summary[SCORE_EVIDENCE]["anchor_policy"] != "P0"
    ):
        raise ValueError("Expected the same oracle-boundary P0 ingest in the C4 report")
    validate_inputs(tables, InputPolicy.from_record(auto["input_policy"]))

    # Open the reference only after validating the saved automatic inputs.
    roots = RuntimePathRoots(
        project_root=PROJECT_ROOT,
        data_root=(PROJECT_ROOT / "data").resolve(),
        artifact_root=args.benchmark.resolve(),
        output_root=PROJECT_ROOT,
        checkpoint_root=PROJECT_ROOT,
        cache_root=PROJECT_ROOT,
        external_asset_root=PROJECT_ROOT,
    )
    release = read_v4(
        args.benchmark.resolve(),
        manifest_sha256=args.benchmark_sha256,
        verify_scene_exports=False,
    )
    video = read_scores(
        release,
        args.projects.resolve(),
        PathResolver(roots),
        projects_sha256=args.projects_sha256,
    )
    rows = _rows(tables, video.clips)
    by_split = {
        split: [row for row in rows if row["split"] == split] for split in SPLITS
    }
    compare = run_path(str(args.compare_script))
    before, after = compare["_cells"](baseline), compare["_cells"](auto)
    write_json(
        sys.stdout,
        {
            "code_commit": source_commit(),
            "oracle_clip_boundaries": True,
            "auto_scope": {
                "dataset": run["dataset_id"],
                "video": run["video_id"],
                "manifest_sha256": run["v4_manifest_sha256"],
                "identity_links_sha256": summary["identity_links_sha256"],
                "match_settings_sha256": summary["match_settings_sha256"],
                "score_reconstruction": summary[SCORE_EVIDENCE],
            },
            "reference": {
                "v4_manifest_sha256": release.manifest_sha256,
                "projects_sha256": video.projects_sha256,
            },
            "overall": _summary(rows),
            "by_split": {split: _summary(group) for split, group in by_split.items()},
            "cells": {
                "versions": [
                    baseline["statistics_version"],
                    auto["statistics_version"],
                ],
                "baseline_report_sha256": sha256(baseline_raw).hexdigest(),
                "c3": compare["_counts"](before),
                "c4": compare["_counts"](after),
                "c3_to_c4": compare["_changes"](before, after),
            },
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
