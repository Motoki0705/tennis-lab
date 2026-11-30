"""Compare score-observation policies on development only, then score the selected run."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from runpy import run_path
from typing import Any

from src.tennis_scene.analytics.point_outcome.auto_score import (
    SCORE_EVIDENCE,
    reconstruct_auto_ledger,
)
from src.tennis_scene.analytics.point_outcome.score_candidates import (
    OBSERVATION_POLICIES,
    ScoreTransition,
)

from src.tennis_scene.clip_studio.project import count_from_dict
from src.tennis_scene.pipeline.provenance.source_identity import source_commit

Row = dict[str, Any]
SPLITS = ("train", "val", "test")
HOLD_AFTER_STOP = "score_chain_interrupted"
C3_HEAD = "1a90df60f59e591e7d6ed1c67bdb46f4f45afcc9"


def _read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def _mask_test(clips: list[Row], points: list[Row]) -> list[Row]:
    hidden = {clip["id"] for clip in clips if clip["split"] == "test"}
    return [
        {
            **point,
            "server_team": None,
            "winner_team": None,
            "evidence_json": {
                **point["evidence_json"],
                "server_side": None,
                "winner_side": None,
                "server_frame": None,
                "winner_frame": None,
                "server_team_missing_reason": None,
                "hold_reason": None,
            },
        }
        if point["clip_id"] in hidden
        else point
        for point in points
    ]


def _point_comparison(clip: Row, reference: Row, evidence: Row) -> Row:
    truth = reference["reference"]
    edges = [ScoreTransition.from_record(row) for row in evidence["transitions"]]
    output: Row = {
        "clip_id": clip["clip_id"],
        "split": clip["split"],
        "hold_reason": evidence["hold_reason"],
        "observations": evidence["observations"],
        "transition_count": len(edges),
        "forward_candidate_count": evidence["following_candidates"],
    }
    for when in ("before", "after"):
        states = {getattr(edge, when) for edge in edges}
        counts = {state.position.count for state in states}
        expected = count_from_dict(truth[when])
        games = {count.games for count in counts}
        output[when] = {
            "candidate_count": len(states),
            "different_counts": len(counts),
            "contains_score": expected in counts,
            "singleton_score_correct": len(counts) == 1 and expected in counts,
            "different_game_counts": len(games),
            "contains_games": expected.games in games,
            "singleton_games_correct": len(games) == 1 and expected.games in games,
            "game_count_estimate": evidence["game_counts"][when],
        }
    expected_before = count_from_dict(truth["before"])
    output["contains_before_state"] = any(
        edge.before.position.count == expected_before
        and edge.server == truth["server_team"]
        and truth["team_a_court_side"] in (None, edge.before.team_a_court_side)
        for edge in edges
    )
    return output


def _summary(rows: list[Row]) -> Row:
    holds = Counter(row["hold_reason"] for row in rows if row["hold_reason"])
    return {
        "clips": len(rows),
        "contains_before_state": sum(row["contains_before_state"] for row in rows),
        "stop_rows": [
            {"clip_id": row["clip_id"], "reason": row["hold_reason"]}
            for row in rows
            if row["hold_reason"] not in (None, HOLD_AFTER_STOP)
        ],
        "holds": dict(holds),
        "interrupted_points": holds[HOLD_AFTER_STOP],
        **{
            when: {
                "contains_score": sum(row[when]["contains_score"] for row in rows),
                "singleton_scores": sum(
                    row[when]["different_counts"] == 1 for row in rows
                ),
                "correct_singleton_scores": sum(
                    row[when]["singleton_score_correct"] for row in rows
                ),
                "contains_games": sum(row[when]["contains_games"] for row in rows),
                "singleton_game_counts": sum(
                    row[when]["different_game_counts"] == 1 for row in rows
                ),
                "correct_singleton_games": sum(
                    row[when]["singleton_games_correct"] for row in rows
                ),
                "candidate_count_sum": sum(
                    row[when]["candidate_count"] for row in rows
                ),
                "candidate_count_histogram": dict(
                    sorted(
                        Counter(row[when]["candidate_count"] for row in rows).items()
                    )
                ),
            }
            for when in ("before", "after")
        },
    }


def _rows(
    clips: list[Row],
    points: list[Row],
    baseline: dict[str, Row],
    evidence: dict[int, Row],
    *,
    development: bool,
) -> list[Row]:
    by_clip = {point["clip_id"]: point for point in points}
    if len(by_clip) != len(points) or set(by_clip) != {clip["id"] for clip in clips}:
        raise ValueError("The fixed Meiji comparison requires one inferred point in every clip")
    return [
        _point_comparison(
            clip, baseline[clip["clip_id"]], evidence[by_clip[clip["id"]]["id"]]
        )
        for clip in clips
        if not development or clip["split"] != "test"
    ]


def _selection_key(report: Row) -> tuple[int, int, int]:
    after = report["after"]
    return (
        after["contains_score"],
        after["correct_singleton_scores"],
        -after["candidate_count_sum"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "final"))
    parser.add_argument("--boundaries", required=True, choices=("oracle", "observed"))
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--statistics", type=Path)
    parser.add_argument("--baseline-statistics", type=Path)
    parser.add_argument("--compare-script", type=Path)
    args = parser.parse_args()

    tables, earlier = _read(args.inputs), _read(args.baseline)
    clips = sorted(
        tables["clips"], key=lambda clip: (clip["global_start_sec"], clip["clip_id"])
    )
    points, pairs = tables["points"], tables["team_pair_assignments"]
    [run] = tables["ingest_runs"]
    summary = run["summary_json"]
    oracle = args.boundaries == "oracle"
    boundary_kind = "oracle_clip" if oracle else "observed"
    baseline = {row["clip_id"]: row for row in earlier["rows"]}
    if (
        run["v4_manifest_sha256"] != earlier["auto_scope"]["manifest_sha256"]
        or summary["identity_links_sha256"]
        != earlier["auto_scope"]["identity_links_sha256"]
        or summary["match_settings_sha256"]
        != earlier["auto_scope"]["match_settings_sha256"]
        or summary["oracle_clip_boundaries"] is not oracle
        or summary["point_inference"]["boundaries"] != boundary_kind
        or summary["input_mode"] != "auto"
        or run["projects_json_sha256"] is not None
        or {clip["clip_id"] for clip in clips} != baseline.keys()
        or any(
            (clip["split"], clip["global_start_sec"])
            != (
                baseline[clip["clip_id"]]["split"],
                baseline[clip["clip_id"]]["start_s"],
            )
            for clip in clips
        )
    ):
        raise ValueError(
            "Candidate evaluation requires matching pinned Meiji inputs and declared boundaries"
        )

    if args.stage == "development":
        from src.tennis_scene.analytics.point_outcome.auto_score import score_evidence

        masked = _mask_test(clips, points)
        reports = {}
        for policy in OBSERVATION_POLICIES:
            config = {**summary[SCORE_EVIDENCE], "observation_policy": policy}
            ledger = reconstruct_auto_ledger(
                {**summary, SCORE_EVIDENCE: config}, clips, masked, pairs
            )
            rows = _rows(
                clips,
                masked,
                baseline,
                {key: score_evidence(state) for key, state in ledger.points.items()},
                development=True,
            )
            reports[policy] = {
                **_summary(rows),
                "by_split": {
                    split: _summary([row for row in rows if row["split"] == split])
                    for split in ("train", "val")
                },
            }
        output = {
            "test_observations_masked": [
                clip["clip_id"] for clip in clips if clip["split"] == "test"
            ],
            "selection": max(
                reports, key=lambda policy: _selection_key(reports[policy])
            ),
            "rules": [
                "most true after scores retained",
                "most correct singleton after scores",
                "fewest distinct after states",
                "service wins a tie",
            ],
            "policies": reports,
        }
    else:
        if args.compare_script is None:
            parser.error("--compare-script is required for the final stage")
        compare = run_path(str(args.compare_script))

        selection = _read(args.selection)
        if summary[SCORE_EVIDENCE]["observation_policy"] != selection["selection"]:
            raise ValueError(
                "The staged ingest must use the observation policy chosen in development"
            )
        final_stats, c3_stats = (
            _read(args.statistics),
            _read(args.baseline_statistics),
        )
        if (
            final_stats["statistics_version"] != "analytics_statistics.v10"
            or c3_stats["statistics_version"] != "analytics_statistics.v9"
            or final_stats["ingest_run_id"] != run["id"]
            or any(
                final_stats[key] != c3_stats[key]
                for key in ("clips_by_split", "manifest_sha256", "identity_manifest_sha256")
            )
            or any(
                report["mode"] != "auto"
                or report["projects_json_sha256"] is not None
                or report["input_policy"]["oracle_clip_boundaries"] is not oracle
                for report in (final_stats, c3_stats)
            )
        ):
            raise ValueError(
                "The cell comparison requires the same Auto manifest, splits and boundaries"
            )
        before, after = compare["_cells"](c3_stats), compare["_cells"](final_stats)
        with args.baseline_statistics.open("rb") as handle:
            c3_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
        rows = _rows(
            clips,
            points,
            baseline,
            {point["id"]: point["evidence_json"][SCORE_EVIDENCE] for point in points},
            development=False,
        )
        output = {
            "code_commit": source_commit(),
            "boundaries": boundary_kind,
            "oracle_clip_boundaries": oracle,
            "auto_scope": {
                **earlier["auto_scope"],
                "score_reconstruction": summary[SCORE_EVIDENCE],
            },
            "reference": earlier["reference"],
            "single_chain": {
                split: {
                    when: earlier_group["count_accuracy"][when]["full"]["correct"]
                    for when in ("before", "after")
                }
                for split, earlier_group in {
                    "overall": earlier["overall"],
                    **earlier["by_split"],
                }.items()
            },
            "development": selection,
            "overall": _summary(rows),
            "by_split": {
                split: _summary([row for row in rows if row["split"] == split])
                for split in SPLITS
            },
            "cells": {
                "c3_reviewed": {
                    "code_commit": C3_HEAD,
                    "statistics_version": c3_stats["statistics_version"],
                    "report_sha256": c3_sha256,
                    **compare["_counts"](before),
                },
                "candidates": compare["_counts"](after),
                "changes": compare["_changes"](before, after),
                "score_cells": [
                    {
                        key: row[key]
                        for key in (
                            "metric_id",
                            "subject_type",
                            "subject_id",
                            "estimate_kind",
                            "status",
                            "numerator",
                            "denominator",
                            "value",
                            "lower_bound",
                            "upper_bound",
                            "unknown_by_reason",
                        )
                    }
                    | {
                        "excluded_by_reason": row["excluded_by_reason"],
                        "scoring_route": row["filters"]["confirmation_evidence"]["by_route"],
                    }
                    for row in final_stats["metric_snapshots"]
                    if row["metric_id"].startswith(("game.", "score."))
                ],
            },
            "rows": rows,
        }
    json.dump(output, sys.stdout, ensure_ascii=False, indent=2, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
