"""Use the approved C15 local predictions to finish the database comparison."""

from __future__ import annotations

import argparse
import json
import math
import signal
import subprocess
from hashlib import sha256
from pathlib import Path
from time import monotonic
from typing import Any

from control_parity import (
    C21_DB_BYTES,
    PLAN_COMMIT,
    RUN,
    _baseline_bytes,
    c21_different_sections,
    compare_controls,
    control_statistics,
    read_back_c15,
    verify_c21_database,
)
from execution import (
    WALL_LIMIT_S,
    check_space,
    database_space,
    fixed_bytes,
    guard_reference_files,
)

from src.tennis_scene.analytics.point_outcome.rules import PointOutcome, ServeAttempt
from src.tennis_scene.analytics.point_outcome.score_candidates import CandidateStep
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    ClipPrediction,
    LocalPoint,
    MatchPrediction,
    ObservedServe,
    SequenceEdge,
    SequenceState,
)
from src.utils.tennis_match import MatchState
from src.utils.tennis_scoring import ScoreCount, ScorePosition
from src.utils.tennis_service import ServiceState

Row = dict[str, Any]
APPROVED_CONTROL_RECEIPT_SHA256 = (
    "88f4f3be1a6b873ac9061311d5620cab200d8beca41507b81643e23900ccb189"
)


def read_approved_control_receipt(saved_controls: Path) -> Row:
    return json.loads(
        fixed_bytes(saved_controls / "parity.json", APPROVED_CONTROL_RECEIPT_SHA256)
    )


def approved_inputs(args: argparse.Namespace) -> tuple[Row, bytes]:
    previous = read_approved_control_receipt(args.saved_controls)
    if (
        previous["status"] != "failed"
        or previous["plan_commit"] != PLAN_COMMIT
        or previous["c21"]["different_sections"] != ["generation"]
        or previous["wall_seconds"] > args.prior_wall_seconds
    ):
        raise ValueError("Saved controls do not match the authorized C15 continuation")
    pin = previous["c15"]["fixed_sha256"]
    fixed_bytes(args.saved_controls / "c15-fixed.json", pin)
    return previous, fixed_bytes(args.saved_controls / "c15-current.json", pin)


def _state(row: Row) -> SequenceState:
    match = row["match"]
    position = match["position"]
    count = ScoreCount(
        **{
            field: tuple(value) if value is not None else None
            for field, value in position["count"].items()
        }
    )
    return SequenceState(
        **{
            **row,
            "match": MatchState(
                **{
                    **match,
                    "position": ScorePosition(**{**position, "count": count}),
                    "first_players": tuple(match["first_players"]),
                    "service": ServiceState(**match["service"]),
                }
            ),
        }
    )


def _point(row: Row) -> LocalPoint:
    outcome = row["outcome"]
    return LocalPoint(
        **{
            **row,
            "outcome": PointOutcome(
                **{
                    **outcome,
                    "serve_attempts": tuple(
                        ServeAttempt(**item) for item in outcome["serve_attempts"]
                    ),
                    "evidence_event_ids": tuple(outcome["evidence_event_ids"]),
                }
            ),
            "serves": tuple(
                ObservedServe(**{**serve, "attempt": ServeAttempt(**serve["attempt"])})
                for serve in row["serves"]
            ),
        }
    )


def restore_prediction(content: bytes) -> MatchPrediction:
    clips = []
    for row in json.loads(content):
        steps = []
        for step in row["steps"]:
            edges = tuple(
                SequenceEdge(
                    **{
                        **edge,
                        "before": _state(edge["before"]),
                        "after": _state(edge["after"]),
                    }
                )
                for edge in step["transitions"]
            )
            steps.append(CandidateStep(**{**step, "transitions": edges}))
        clips.append(
            ClipPrediction(
                **{
                    **row,
                    "points": tuple(_point(point) for point in row["points"]),
                    "steps": tuple(steps),
                    "forward_edge_counts": tuple(row["forward_edge_counts"]),
                }
            )
        )
    prediction = MatchPrediction(tuple(clips))
    if _baseline_bytes(prediction) != content:
        raise ValueError("Restored C15 prediction differs from the captured output")
    return prediction


def verify_saved_c21(
    engine,
    args: argparse.Namespace,
    previous: Row,
    frozen_c21: Row,
) -> Row:
    pins = frozen_c21["run_raw_output_sha256"]
    previous_c21 = previous["c21"]
    frozen = json.loads(
        fixed_bytes(args.fixed_statistics, pins["c21_meiji_statistics_json"])
    )
    actual = json.loads(
        fixed_bytes(
            args.saved_controls / "c21-statistics.json",
            previous_c21["statistics_sha256"],
        )
    )
    fixed_bytes(args.fixed_c18, pins["c18_observed_facts_json"])
    audited = json.loads((args.saved_controls / "c18-sql-audit.json").read_bytes())
    projection = frozen_c21["database"]["sequence_result_sha256"]
    differences = c21_different_sections(frozen, actual)
    if (
        differences
        or audited != previous["c18"]["audit"]
        or audited["mismatches"]
        or audited["result_sha256"] != projection
        or previous_c21["projection_sha256"] != projection
        or previous["c18"]["fixed_sha256"] != pins["c18_observed_facts_json"]
    ):
        raise ValueError(f"Saved C18/C21 comparison differs: {differences}")
    generations = verify_c21_database(
        engine, actual, frozen, frozen_c21, previous["head"]
    )
    return {
        "owner_team_id": actual["owner_team_id"],
        "statistics_sha256": previous_c21["statistics_sha256"],
        "fixed_generation": frozen["generation"],
        "statistics_generation": actual["generation"],
        **generations,
        "different_sections": differences,
        "cells": len(actual["metric_snapshots"]),
    }


def resume(args: argparse.Namespace) -> None:
    from src.tennis_scene.analytics.comparison.sequence_baseline import (
        project_score_prefix,
    )
    from src.tennis_scene.analytics.db.connection import analytics_engine
    from src.tennis_scene.analytics.ingest.sequence_store import (
        SequenceComparison,
        persist_annotated_sequence,
    )
    from src.tennis_scene.analytics.point_outcome.inputs import digest_json
    from src.tennis_scene.analytics.point_outcome.sequence.baseline import (
        BASELINE_VERSION,
    )
    from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
        read_meiji_observations,
    )
    from src.tennis_scene.analytics.point_outcome.sequence.projection import PLAYER_PINS
    from src.utils.io import write_json_atomic

    started = monotonic()
    output = args.output
    output.mkdir(parents=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", PLAN_COMMIT, head], check=True
    )
    report: Row = {
        "status": "running",
        "head": head,
        "plan_commit": PLAN_COMMIT,
        "saved_receipt_sha256": APPROVED_CONTROL_RECEIPT_SHA256,
        "prior_wall_seconds": args.prior_wall_seconds,
    }
    engine = analytics_engine()

    def expire(*_args: object) -> None:
        raise RuntimeError("C15 continuation exceeds the remaining six-hour budget")

    previous_handler = signal.signal(signal.SIGALRM, expire)
    try:
        previous, saved_prediction = approved_inputs(args)
        remaining = WALL_LIMIT_S - args.prior_wall_seconds - (monotonic() - started)
        if not math.isfinite(remaining) or remaining <= 0:
            raise RuntimeError("No remaining execution budget")
        signal.setitimer(signal.ITIMER_REAL, remaining)
        report["initial_space"] = database_space(engine, args.compose_project, output)
        check_space(report["initial_space"], C21_DB_BYTES)
        frozen_c21 = json.loads(
            (
                RUN.parent / "run-i3392-match-sequence-analytics/receipts.json"
            ).read_bytes(),
        )
        report["c21_saved"] = verify_saved_c21(engine, args, previous, frozen_c21)
        owner = report["c21_saved"]["owner_team_id"]

        player_pin = PLAYER_PINS["match_default"]
        fixed_bytes(args.players, player_pin)
        observed = read_meiji_observations(
            args.meiji, boundaries="observed", opening="unknown"
        )
        projection = project_score_prefix(
            observed.match, restore_prediction(saved_prediction)
        )
        comparison = SequenceComparison(
            BASELINE_VERSION, digest_json(observed.pins), player_pin
        )
        scope = persist_annotated_sequence(
            engine,
            owner,
            observed,
            projection,
            identity_condition="match_default",
            source_head=head,
            comparison=comparison,
        )
        report["c15"] = {
            **scope,
            "prediction_sha256": sha256(saved_prediction).hexdigest(),
            "projection_rows": len(projection.points),
            "score_edges": len(projection.transitions),
        }
        control = control_statistics(
            engine,
            owner,
            args.meiji,
            output,
            scope,
            "c15",
            BASELINE_VERSION,
        )
        stored_projection, stored_generation, differences = read_back_c15(
            engine, scope, control
        )
        report["c15"].update(
            stored_projection_sha256=stored_projection,
            generated_generation=control["generation"],
            stored_generation=stored_generation,
            statistics_sha256=sha256(
                (output / "c15-statistics.json").read_bytes()
            ).hexdigest(),
            cells=len(control["metric_snapshots"]),
            different_sections=differences,
        )
        if (
            stored_projection != scope["result_sha256"]
            or stored_generation != control["generation"]
            or differences
        ):
            raise ValueError(
                f"C15 persisted projection or statistics differ: {differences}"
            )
        report["final_space"] = database_space(engine, args.compose_project, output)
        check_space(report["final_space"], 0)
        report["status"] = "passed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        report["wall_seconds"] = monotonic() - started
        report["cumulative_wall_seconds"] = (
            args.prior_wall_seconds + report["wall_seconds"]
        )
        write_json_atomic(output / "resume-c15.json", report)
        engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "meiji",
        "output",
        "players",
        "fixed-c18",
        "fixed-statistics",
        "saved-controls",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--compose-project", required=True)
    parser.add_argument("--prior-wall-seconds", type=float, required=True)
    parser.add_argument(
        "--rebuild", action="store_true", help="build C21 in a fresh DB"
    )
    args = parser.parse_args()
    guard_reference_files()
    if args.rebuild:
        previous, saved_prediction = approved_inputs(args)
        compare_controls(
            args,
            saved_c15=(
                restore_prediction(saved_prediction),
                previous["c15"]["fixed_sha256"],
            ),
            prior_wall_seconds=args.prior_wall_seconds,
        )
    else:
        resume(args)


if __name__ == "__main__":
    main()
