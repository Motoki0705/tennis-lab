"""Persist observed sequence comparisons and retain the outputs for split scoring."""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import monotonic
from typing import Any

from alembic import command
from control_parity import (
    C15_FIRST_STOP,
    C15_PROJECTION_SHA256,
    C21_DB_BYTES,
    PLAN_COMMIT,
    RUN,
    _baseline_bytes,
    c21_different_sections,
    read_back_c15,
    verify_c21_database,
)
from degraded import (
    C22_CONDITIONS_SHA256,
    E2_REASON,
    ConditionInputs,
    development_conditions,
    observation_fingerprint,
    open_observations,
    prepare_condition,
)
from execution import (
    WALL_LIMIT_S,
    DPBudget,
    check_space,
    database_space,
    fixed_bytes,
    guard_reference_files,
)
from pilot import Condition
from player_inputs import load_player_windows, project_windows
from scope_writer import read_identity_inputs, write_statistics
from sqlalchemy import insert, inspect

from src.tennis_scene.analytics.comparison.sequence_baseline import project_score_prefix
from src.tennis_scene.analytics.db.connection import analytics_engine, migration_config
from src.tennis_scene.analytics.db.models import Base
from src.tennis_scene.analytics.export import write_json
from src.tennis_scene.analytics.ingest.sequence_store import (
    SequenceComparison,
    persist_annotated_sequence,
)
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.point_outcome.sequence.baseline import (
    BASELINE_VERSION,
    infer_baseline,
)
from src.tennis_scene.analytics.point_outcome.sequence.projection import (
    ESTIMATOR,
    PLAYER_PINS,
    project_sequence,
)
from src.utils.io import write_json_atomic

Row = dict[str, Any]
_TABLES = Base.metadata.tables


def open_scope(engine) -> int:
    if inspect(engine).get_table_names(schema="public"):
        raise ValueError("Replay requires a fresh dedicated database")
    command.upgrade(migration_config(), "0009")
    with engine.begin() as connection:
        org = connection.execute(
            insert(_TABLES["organizations"])
            .values(slug="c23", name="C23")
            .returning(_TABLES["organizations"].c.id)
        ).scalar_one()
        return connection.execute(
            insert(_TABLES["teams"])
            .values(organization_id=org, slug="c23", name="C23")
            .returning(_TABLES["teams"].c.id)
        ).scalar_one()


def save_statistics(path: Path, result: Row) -> str:
    with path.open("x") as handle:
        write_json(handle, result)
    return sha256(path.read_bytes()).hexdigest()


def check_control(
    engine,
    scope: Row,
    output: Path,
    result: Row,
    capture: Path,
    head: str,
    method: str,
) -> Row:
    controls = json.loads((RUN / "control-parity.json").read_bytes())
    if controls["status"] != "passed":
        raise ValueError("The reference C23 control was not accepted")
    if method == ESTIMATOR:
        receipts = json.loads(
            (
                RUN.parent / "run-i3392-match-sequence-analytics/receipts.json"
            ).read_bytes()
        )
        pin = receipts["run_raw_output_sha256"]["c21_meiji_statistics_json"]
        fixed = json.loads(fixed_bytes(capture, pin))
        current = json.loads(output.read_bytes())
        different = c21_different_sections(fixed, current)
        if different:
            raise ValueError(f"Preloaded C21 statistics differ: {different}")
        return verify_c21_database(engine, current, fixed, receipts, head)

    fixed = json.loads(fixed_bytes(capture, controls["c15"]["statistics_sha256"]))
    different = c21_different_sections(fixed, json.loads(output.read_bytes()))
    stored, generation, readback = read_back_c15(engine, scope, result)
    if (
        different
        or readback
        or stored != C15_PROJECTION_SHA256
        or generation != result["generation"]
    ):
        raise ValueError(
            f"Preloaded C15 statistics or readback differ: {different}, {readback}"
        )
    return {"stored_projection_sha256": stored, "stored_generation": generation}


def run_condition(
    engine,
    owner: int,
    case: Condition,
    condition: ConditionInputs,
    windows,
    identity,
    head: str,
    directory: Path,
    fixed_controls: dict[str, Path] | None,
) -> Row:
    directory.mkdir()
    started = monotonic()
    observed = condition.observed
    expected = digest_json(observation_fingerprint(observed))
    report: Row = {
        "condition": asdict(case),
        "observation_sha256": condition.sha256,
        "realized": condition.realized,
        "methods": {},
    }
    write_json_atomic(directory / "edits.json", dict(condition.ledger))
    try:
        derived, players_sha = project_windows(windows, observed)
        report["player_evidence_sha256"] = players_sha
        if case.axis == "B-control" and players_sha != windows.fixed_document_sha256:
            raise ValueError(
                "Unedited C16 windows differ from the fixed wrists-auto evidence"
            )
        # Both methods receive the same prepared observations and DB release. The
        # C15 inference uses the S3 rosters while DP also consumes C16 candidates.
        for method in (ESTIMATOR, BASELINE_VERSION):
            observed_hash = digest_json(observation_fingerprint(observed))
            if observed_hash != expected:
                raise ValueError(f"{method} received different edited observations")
            item: Row = {"consumed_observation_contents_sha256": observed_hash}
            report["methods"][method] = item
            before = monotonic()
            comparison = SequenceComparison(method, condition.sha256, players_sha)
            if method == ESTIMATOR:
                dp = DPBudget()
                try:
                    with dp.alarm():
                        projection = project_sequence(
                            observed.match, derived, check_budget=dp.check
                        )
                finally:
                    item["dp"] = dp.receipt()
                if fixed_controls is not None:
                    comparison = None
            else:
                baseline = infer_baseline(observed.match)
                projection = project_score_prefix(observed.match, baseline)
                if fixed_controls is not None:
                    fixed = json.loads((RUN / "control-parity.json").read_bytes())[
                        "c15"
                    ]
                    stopping = next(
                        (
                            [clip.clip_id, step.hold_reason]
                            for clip in baseline.clips
                            for step in clip.steps
                            if step.hold_reason not in (None, "score_chain_interrupted")
                        ),
                        None,
                    )
                    if (
                        sha256(_baseline_bytes(baseline)).hexdigest()
                        != fixed["fixed_sha256"]
                        or stopping != C15_FIRST_STOP
                    ):
                        raise ValueError(
                            "Unedited C15 local results differ from the fixed control"
                        )
                    comparison = SequenceComparison(
                        BASELINE_VERSION,
                        digest_json(observed.pins),
                        PLAYER_PINS["match_default"],
                    )
            item["inference_wall_seconds"] = monotonic() - before
            before = monotonic()
            scope = persist_annotated_sequence(
                engine,
                owner,
                observed,
                projection,
                identity_condition="match_default",
                source_head=head,
                comparison=comparison,
            )
            item["scope"] = scope
            estimator = comparison.estimator if comparison is not None else None
            result, evidence = write_statistics(
                engine,
                owner,
                scope,
                observed,
                windows,
                identity,
                estimator=estimator,
                observation_sha256=comparison.observation_sha256
                if comparison is not None
                else None,
            )
            if evidence["verified_observation_contents_sha256"] != expected:
                raise ValueError(
                    f"{method} stored statistics with different edited observations"
                )
            item["evidence"] = evidence
            path = directory / f"{method}-statistics.json"
            item["statistics_sha256"] = save_statistics(path, result)
            predictions = {
                "points": projection.points,
                "result_sha256": scope["result_sha256"],
            }
            predicted = directory / f"{method}-points.json"
            write_json_atomic(predicted, predictions)
            item["predictions_sha256"] = sha256(predicted.read_bytes()).hexdigest()
            if fixed_controls is not None:
                item["control_parity"] = check_control(
                    engine,
                    scope,
                    path,
                    result,
                    fixed_controls[method],
                    head,
                    method,
                )
            item["database_and_statistics_seconds"] = monotonic() - before
        return report
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        report["wall_seconds"] = monotonic() - started
        write_json_atomic(directory / "condition.json", report)


def replay(args: argparse.Namespace) -> None:
    started = monotonic()
    if not 0 <= args.prior_wall_seconds < WALL_LIMIT_S or args.retained_db_bytes < 0:
        raise ValueError("Invalid elapsed time or retained database bytes")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", PLAN_COMMIT, head], check=True
    )
    output = args.output
    output.mkdir(parents=True)
    receipt: Row = {
        "status": "running",
        "head": head,
        "plan_commit": PLAN_COMMIT,
        "c22_conditions_sha256": C22_CONDITIONS_SHA256,
        "prior_wall_seconds": args.prior_wall_seconds,
        "conditions": [],
        "retained_db_bytes": args.retained_db_bytes,
        "inapplicable": {"E2": E2_REASON},
    }
    engine = analytics_engine()
    try:
        receipt["initial_space"] = database_space(engine, args.compose_project, output)
        reserve = args.retained_db_bytes + 2 * C21_DB_BYTES
        check_space(receipt["initial_space"], reserve)
        owner = open_scope(engine)
        inputs = open_observations(args.meiji)
        players = load_player_windows(args.meiji, args.players, inputs.original)
        identities = read_identity_inputs(args.meiji, players)
        receipt["input_wall_seconds"] = monotonic() - started
        fixed_controls = None
        cases = development_conditions()
        if args.phase == "preflight":
            receipt["development_conditions"] = len(cases)
            before = monotonic()
            e_control = prepare_condition(inputs, Condition("E-control", 0.0, 42))
            _, e_players = project_windows(players, e_control.observed)
            receipt["e_control_inputs"] = {
                "hypotheses": sum(
                    len(row["alignment"]) for row in e_control.ledger.values()
                ),
                "adopted": sum(
                    len(row.events) for row in e_control.observed.release.clips
                ),
                "observation_sha256": e_control.sha256,
                "c16_sha256": e_players,
                "wall_seconds": monotonic() - before,
            }
            cases = (Condition("B-control", 0.0, 42),)
            fixed_controls = {
                ESTIMATOR: args.fixed_statistics,
                BASELINE_VERSION: args.fixed_c15_statistics,
            }
        for case in cases:
            before = monotonic()
            condition = prepare_condition(inputs, case)
            preparation = monotonic() - before
            directory = output / case.label
            result = run_condition(
                engine,
                owner,
                case,
                condition,
                players,
                identities,
                head,
                directory,
                fixed_controls,
            )
            space = database_space(engine, args.compose_project, output)
            elapsed = monotonic() - started
            receipt["conditions"].append(
                {
                    "condition": case.label,
                    "prepare_seconds": preparation,
                    "wall_seconds": monotonic() - before,
                    "space": space,
                    "receipt_sha256": sha256(
                        (directory / "condition.json").read_bytes()
                    ).hexdigest(),
                    "observation_sha256": result["observation_sha256"],
                }
            )
            check_space(
                space, reserve if case is not cases[-1] else args.retained_db_bytes
            )
            if args.prior_wall_seconds + elapsed >= WALL_LIMIT_S:
                raise RuntimeError("C23 reached the approved six-hour wall budget")
            write_json_atomic(output / "replay.json", receipt)
        if args.phase == "preflight":
            [row] = receipt["conditions"]
            # An estimate from the unedited B pair. The fitted and edited
            # conditions may have different costs, and scoring is a separate job.
            receipt["development_wall_estimate_seconds"] = (
                args.prior_wall_seconds
                + monotonic()
                - started
                + receipt["input_wall_seconds"]
                + row["wall_seconds"] * receipt["development_conditions"]
            )
            if receipt["development_wall_estimate_seconds"] >= WALL_LIMIT_S:
                raise RuntimeError(
                    "Measured C23 replay cost forecasts a six-hour overrun"
                )
        receipt["status"] = "passed"
    except Exception as error:
        receipt["status"] = "failed"
        receipt["error"] = str(error)
        raise
    finally:
        receipt["wall_seconds"] = monotonic() - started
        receipt["cumulative_wall_seconds"] = (
            args.prior_wall_seconds + receipt["wall_seconds"]
        )
        write_json_atomic(output / "replay.json", receipt)
        engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "development"))
    for name in ("meiji", "players", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fixed-statistics", type=Path)
    parser.add_argument("--fixed-c15-statistics", type=Path)
    parser.add_argument("--compose-project", required=True)
    parser.add_argument("--prior-wall-seconds", type=int, required=True)
    parser.add_argument("--retained-db-bytes", type=int, required=True)
    args = parser.parse_args()
    if args.phase == "preflight" and (
        args.fixed_statistics is None or args.fixed_c15_statistics is None
    ):
        parser.error("preflight requires the fixed C21 and accepted C15 statistics")
    guard_reference_files()
    replay(args)


if __name__ == "__main__":
    main()
