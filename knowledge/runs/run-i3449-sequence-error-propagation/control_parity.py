"""Verify the C15, C18 and C21 controls using observations alone."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from runpy import run_path
from time import monotonic
from typing import TYPE_CHECKING, Any

from execution import (
    WALL_LIMIT_S,
    DPBudget,
    check_space,
    database_space,
    fixed_bytes,
    guard_reference_files,
)

if TYPE_CHECKING:
    from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
        MatchPrediction,
    )

C15_HEAD = "726fe7520e99386c1712ec7d6516d3a28d677f0f"
C15_PROJECTION_SHA256 = (
    "998cfc46f9a066d7c340df6a75a94892141503fafef5901463625c2989e90677"
)
C15_FIRST_STOP = ["video_000/clip_011", "first_fault_without_second_serve"]
C21_DB_BYTES = 22_017_715
PLAN_COMMIT = "fd8c1ae193e9b788597085f4cea6e9608b41f77a"
RUN = Path(__file__).resolve().parent


def baseline_record(prediction) -> list[dict[str, Any]]:
    records = [asdict(clip) for clip in prediction.clips]
    for row in records:
        del row["local_seconds"]
    return records


def frozen_baseline(root: Path, archives: Path) -> bytes:
    """Load the original C15 implementation in a separate interpreter."""
    archive = archives / "c15-source"
    archive.mkdir()
    source = subprocess.check_output(["git", "archive", C15_HEAD, "src"])
    subprocess.run(["tar", "-xf", "-"], cwd=archive, input=source, check=True)
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join((str(archive), os.environ["C23_OVERLAY"])),
    }
    return subprocess.check_output(
        [
            sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            "c15-snapshot",
            str(root),
        ],
        cwd=archive,
        env=env,
    )


def _baseline_bytes(prediction) -> bytes:
    return (
        json.dumps(baseline_record(prediction), sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def _c21_content(value: Any) -> Any:
    # C21 fingerprints the execution HEAD as part of the stored sequence input.
    if isinstance(value, dict):
        return {
            key: _c21_content(item)
            for key, item in value.items()
            if key not in {"generation", "created_at", "updated_at"}
        }
    if isinstance(value, list):
        return [_c21_content(item) for item in value]
    return value


def c21_different_sections(fixed: dict[str, Any], current: dict[str, Any]) -> list[str]:
    before = _c21_content(fixed)
    after = _c21_content(current)
    return sorted(
        key
        for key in before.keys() | after.keys()
        if key not in before or key not in after or before[key] != after[key]
    )


def control_statistics(
    engine,
    owner: int,
    meiji: Path,
    output: Path,
    scope: dict[str, Any],
    name: str,
    estimator: str | None = None,
) -> dict[str, Any]:
    from src.tennis_scene.analytics.__main__ import main as analytics
    from src.tennis_scene.analytics.db.statistics import generate_statistics
    from src.tennis_scene.analytics.export import write_json
    from src.tennis_scene.analytics.metrics import ANNOTATED_SEQUENCE
    from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
        V6_IDENTITY_LINKS,
        V6_MANIFEST,
    )

    root = meiji / "benchmarks/multiview-v6"
    links = root.with_name("multiview-v6-identity") / V6_MANIFEST / "match_default"
    scope_args = [
        "--owner-team",
        str(owner),
        "--benchmark",
        str(root),
        "--manifest-sha256",
        V6_MANIFEST,
        "--ingest-run",
        str(scope["ingest_run_id"]),
    ]
    for step, extra in (
        ("hitter", []),
        ("geometry", []),
        (
            "identity",
            [
                "--auto-identity-dir",
                str(links),
                "--identity-links-sha256",
                V6_IDENTITY_LINKS,
            ],
        ),
    ):
        with (
            (output / f"{name}-{step}.json").open("w") as handle,
            redirect_stdout(handle),
        ):
            if analytics([step, *scope_args, *extra]) != 0:
                raise ValueError(f"{name}: {step} failed")
    result = generate_statistics(
        engine,
        match_context_id=scope["match_context_id"],
        owner_team_id=owner,
        manifest_sha256=V6_MANIFEST,
        identity_manifest_sha256=V6_MANIFEST,
        mode=ANNOTATED_SEQUENCE,
        comparison_estimator=estimator,
    )
    with (output / f"{name}-statistics.json").open("w") as handle:
        write_json(handle, result)
    return result


def verify_c21_database(
    engine,
    current: dict[str, Any],
    fixed: dict[str, Any],
    receipts: dict[str, Any],
    head: str,
) -> dict[str, str]:
    from sqlalchemy import select

    from src.tennis_scene.analytics.db.models import Base
    from src.tennis_scene.analytics.db.statistics import (
        _fingerprint,
        read_statistics_tables,
    )
    from src.tennis_scene.analytics.ingest.sequence_store import _stored_projection
    from src.tennis_scene.analytics.metrics import ANNOTATED_SEQUENCE

    runs = Base.metadata.tables["match_sequence_runs"]
    projection = receipts["database"]["sequence_result_sha256"]
    with engine.connect() as connection:
        connection.exec_driver_sql("SET TRANSACTION READ ONLY")
        all_runs = connection.scalars(select(runs.c.id)).all()
        tables, policy = read_statistics_tables(
            connection,
            current["match_context_id"],
            current["owner_team_id"],
            ANNOTATED_SEQUENCE,
            None,
            None,
            current["manifest_sha256"],
        )
        [run] = tables["match_sequence_runs"]
        if (
            all_runs != [run["id"]]
            or run["source_head"] != head
            or run["result_sha256"] != projection
            or _stored_projection(connection, run) != projection
        ):
            raise ValueError("Dedicated DB differs from the C21 control scope")

    fixed_head = receipts["implementation_heads"][
        "post_review_meiji_build_c14_upgrade_and_c18_parity"
    ]
    version = current["statistics_version"]
    rebound = {**tables, "match_sequence_runs": [{**run, "source_head": fixed_head}]}
    reproduced = _fingerprint(rebound, policy, version=version)
    if (
        _fingerprint(tables, policy, version=version) != current["generation"]
        or reproduced != fixed["generation"]
        or reproduced != receipts["database"]["statistics_generation"]
    ):
        raise ValueError("C21 generations differ after checking their source HEADs")
    return {
        "source_head": run["source_head"],
        "fixed_source_head": fixed_head,
        "generation_with_fixed_source_head": reproduced,
    }


def read_back_c15(
    engine, scope: dict[str, Any], control: dict[str, Any]
) -> tuple[str, str, list[str]]:
    from sqlalchemy import select

    from src.tennis_scene.analytics.db.models import Base
    from src.tennis_scene.analytics.db.statistics import (
        _fingerprint,
        read_statistics_tables,
    )
    from src.tennis_scene.analytics.ingest.sequence_store import _stored_projection
    from src.tennis_scene.analytics.metrics import ANNOTATED_SEQUENCE, MetricRecord
    from src.tennis_scene.analytics.point_outcome.sequence.baseline import (
        BASELINE_VERSION,
    )

    snapshots = Base.metadata.tables["metric_snapshots"]
    with engine.connect() as connection:
        connection.exec_driver_sql("SET TRANSACTION READ ONLY")
        tables, policy = read_statistics_tables(
            connection,
            scope["match_context_id"],
            control["owner_team_id"],
            ANNOTATED_SEQUENCE,
            None,
            None,
            control["manifest_sha256"],
            comparison_estimator=BASELINE_VERSION,
        )
        [run] = tables["match_sequence_runs"]
        if run["id"] != scope["sequence_run_id"]:
            raise ValueError("C15 scope points to another stored sequence")
        projection = _stored_projection(connection, run)
        generation = _fingerprint(tables, policy, version=control["statistics_version"])
        rows = connection.execute(
            select(snapshots)
            .where(
                snapshots.c.match_context_id == scope["match_context_id"],
                snapshots.c.owner_team_id == control["owner_team_id"],
            )
            .order_by(snapshots.c.id)
        ).mappings()
        stored = []
        for row in rows:
            record = MetricRecord.from_record(row).to_record()
            filters = record["filters"]
            if (
                row["archived"]
                or filters["generation"] != generation
                or filters["comparison_estimator"] != BASELINE_VERSION
            ):
                raise ValueError(
                    f"C15 cell {row['id']} does not belong to the comparison generation"
                )
            unknown: Counter[str] = Counter()
            for route in filters["confirmation_evidence"]["by_route"].values():
                unknown.update(route["unknown_by_reason"])
            stored.append(
                {"id": row["id"], **record, "unknown_by_reason": dict(unknown)}
            )

    difference = c21_different_sections(
        {
            "generation": control["generation"],
            "metric_snapshots": control["metric_snapshots"],
        },
        {"generation": generation, "metric_snapshots": stored},
    )
    return projection, generation, difference


def compare_controls(
    args: argparse.Namespace,
    *,
    saved_c15: tuple[MatchPrediction, str] | None = None,
    prior_wall_seconds: float = 0.0,
) -> None:
    from alembic import command
    from sqlalchemy import insert, inspect

    from src.tennis_scene.analytics.comparison.sequence_baseline import (
        project_score_prefix,
    )
    from src.tennis_scene.analytics.db.connection import (
        analytics_engine,
        migration_config,
    )
    from src.tennis_scene.analytics.db.models import Base
    from src.tennis_scene.analytics.ingest.sequence_store import (
        SequenceComparison,
        persist_annotated_sequence,
    )
    from src.tennis_scene.analytics.point_outcome.inputs import digest_json
    from src.tennis_scene.analytics.point_outcome.sequence.baseline import (
        BASELINE_VERSION,
        infer_baseline,
    )
    from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
        V6_MANIFEST,
        read_meiji_observations,
    )
    from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
        load_player_evidence,
    )
    from src.tennis_scene.analytics.point_outcome.sequence.projection import (
        PLAYER_PINS,
        project_sequence,
    )
    from src.utils.io import write_json_atomic

    started = monotonic()
    if (
        not math.isfinite(prior_wall_seconds)
        or not 0 <= prior_wall_seconds < WALL_LIMIT_S
    ):
        raise ValueError("No remaining execution budget")
    output = args.output
    output.mkdir(parents=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", PLAN_COMMIT, head], check=True
    )
    c21 = RUN.parent / "run-i3392-match-sequence-analytics"
    receipts = json.loads((c21 / "receipts.json").read_bytes())
    pins = receipts["run_raw_output_sha256"]
    c18_bytes = fixed_bytes(args.fixed_c18, pins["c18_observed_facts_json"])
    c21_bytes = fixed_bytes(args.fixed_statistics, pins["c21_meiji_statistics_json"])

    report: dict[str, Any] = {
        "head": head,
        "plan_commit": PLAN_COMMIT,
        "prior_wall_seconds": prior_wall_seconds,
        "status": "running",
    }
    engine = analytics_engine()
    dp_usage = None
    try:
        report["initial_space"] = database_space(engine, args.compose_project, output)
        check_space(report["initial_space"], 2 * C21_DB_BYTES)
        if inspect(engine).get_table_names(schema="public"):
            raise ValueError("C21 control requires a fresh dedicated database")
        command.upgrade(migration_config(), "0009")
        tables = Base.metadata.tables
        with engine.begin() as connection:
            org = connection.execute(
                insert(tables["organizations"])
                .values(slug="c23", name="C23")
                .returning(tables["organizations"].c.id)
            ).scalar_one()
            owner = connection.execute(
                insert(tables["teams"])
                .values(organization_id=org, slug="c23", name="C23")
                .returning(tables["teams"].c.id)
            ).scalar_one()

        observed = read_meiji_observations(
            args.meiji, boundaries="observed", opening="unknown"
        )
        if saved_c15 is None:
            baseline = infer_baseline(observed.match)
            old = frozen_baseline(args.meiji, output)
            (output / "c15-fixed.json").write_bytes(old)
            fixed_sha = sha256(old).hexdigest()
        else:
            baseline, fixed_sha = saved_c15
        current = _baseline_bytes(baseline)
        (output / "c15-current.json").write_bytes(current)
        report["c15"] = {
            "fixed_head": C15_HEAD,
            "fixed_sha256": fixed_sha,
            "current_sha256": sha256(current).hexdigest(),
            "prediction_source": "saved_control" if saved_c15 else "replay",
            "point_candidates": sum(len(clip.points) for clip in baseline.clips),
            "stops": [
                [clip.clip_id, step.hold_reason]
                for clip in baseline.clips
                for step in clip.steps
                if step.hold_reason not in (None, "score_chain_interrupted")
            ],
        }
        if report["c15"]["current_sha256"] != fixed_sha:
            raise ValueError("Unedited C15 prediction differs from its fixed output")
        if report["c15"]["point_candidates"] != 74 or report["c15"]["stops"][:1] != [
            C15_FIRST_STOP
        ]:
            raise ValueError(
                "C15 point coverage or first stop differs from the control"
            )

        release = observed.release
        player_pin = PLAYER_PINS["match_default"]
        evidence = load_player_evidence(
            args.players,
            player_pin,
            observed.match,
            dataset=release.dataset_id,
            video=release.video_id,
            manifest=V6_MANIFEST,
            sums=release.sha256sums_sha256,
            condition="match_default",
        )
        budget = DPBudget()
        try:
            with budget.alarm():
                projection = project_sequence(
                    observed.match, evidence, terminal_mode="unconstrained",
                    sequence_rules="legacy", check_budget=budget.check,
                )
        finally:
            dp_usage = budget.receipt()
        receipt = persist_annotated_sequence(
            engine,
            owner,
            observed,
            projection,
            identity_condition="match_default",
            source_head=head,
        )
        if receipt["result_sha256"] != receipts["database"]["sequence_result_sha256"]:
            raise ValueError("Unedited C21 projection differs from its fixed hash")
        audit = run_path(str(c21 / "audit_db.py"))["audit"]
        audited = audit(json.loads(c18_bytes), owner, receipt["sequence_run_id"], head)
        write_json_atomic(output / "c18-sql-audit.json", audited)
        if audited["mismatches"]:
            raise ValueError("C21 projection disagrees with the fixed C18 facts")
        report["c18"] = {
            "fixed_sha256": sha256(c18_bytes).hexdigest(),
            "audit": audited,
        }

        fresh = control_statistics(engine, owner, args.meiji, output, receipt, "c21")
        new_bytes = (output / "c21-statistics.json").read_bytes()
        fixed = json.loads(c21_bytes)
        updated = json.loads(new_bytes)
        mismatch = c21_different_sections(fixed, updated)
        report["c21"] = {
            "fixed_statistics_sha256": pins["c21_meiji_statistics_json"],
            "statistics_sha256": sha256(new_bytes).hexdigest(),
            "fixed_generation": fixed["generation"],
            "statistics_generation": updated["generation"],
            "projection_sha256": receipt["result_sha256"],
            "different_sections": mismatch,
            "cells": len(fresh["metric_snapshots"]),
        }
        if mismatch:
            raise ValueError(f"C21 fixed statistics sections differ: {mismatch}")
        report["c21"].update(
            verify_c21_database(engine, updated, fixed, receipts, head)
        )

        space = database_space(engine, args.compose_project, output)
        report["dp_space"] = space
        check_space(space, C21_DB_BYTES)
        legacy_projection = project_score_prefix(observed.match, baseline)
        report["c15"]["projection_sha256"] = digest_json(asdict(legacy_projection))
        if report["c15"]["projection_sha256"] != C15_PROJECTION_SHA256:
            raise ValueError("C15 projection differs from the fixed v6 control hash")
        comparison = SequenceComparison(
            BASELINE_VERSION, digest_json(observed.pins), player_pin
        )
        old_scope = persist_annotated_sequence(
            engine,
            owner,
            observed,
            legacy_projection,
            identity_condition="match_default",
            source_head=head,
            comparison=comparison,
        )
        report["c15"]["scope"] = old_scope
        legacy = control_statistics(
            engine, owner, args.meiji, output, old_scope, "c15", BASELINE_VERSION
        )
        stored_projection, stored_generation, differences = read_back_c15(
            engine, old_scope, legacy
        )
        report["c15"].update(
            stored_projection_sha256=stored_projection,
            generated_generation=legacy["generation"],
            stored_generation=stored_generation,
            statistics_sha256=sha256(
                (output / "c15-statistics.json").read_bytes()
            ).hexdigest(),
            cells=len(legacy["metric_snapshots"]),
            different_sections=differences,
        )
        if (
            old_scope["result_sha256"] != C15_PROJECTION_SHA256
            or stored_projection != C15_PROJECTION_SHA256
            or stored_generation != legacy["generation"]
            or not legacy["metric_snapshots"]
            or differences
        ):
            raise ValueError(
                f"C15 persisted projection or statistics differ: {differences}"
            )
        report["final_space"] = database_space(engine, args.compose_project, output)
        check_space(report["final_space"], 0)
        if prior_wall_seconds + monotonic() - started >= WALL_LIMIT_S:
            raise RuntimeError("Comparison exceeds the remaining six-hour budget")
        report["status"] = "passed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        raise
    finally:
        report["wall_seconds"] = monotonic() - started
        report["cumulative_wall_seconds"] = prior_wall_seconds + report["wall_seconds"]
        if dp_usage is not None:
            report["dp_budget"] = dp_usage
        write_json_atomic(output / "parity.json", report)
        engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    snapshot = commands.add_parser("c15-snapshot")
    snapshot.add_argument("meiji", type=Path)
    parity = commands.add_parser("parity")
    for name in ("meiji", "output", "players", "fixed-c18", "fixed-statistics"):
        parity.add_argument(f"--{name}", type=Path, required=True)
    parity.add_argument("--compose-project", required=True)
    args = parser.parse_args()
    guard_reference_files()
    if args.command == "c15-snapshot":
        from src.tennis_scene.analytics.point_outcome.sequence.baseline import (
            infer_baseline,
        )
        from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
            read_meiji_observations,
        )

        observations = read_meiji_observations(
            args.meiji, boundaries="observed", opening="unknown"
        )
        sys.stdout.buffer.write(_baseline_bytes(infer_baseline(observations.match)))
    else:
        compare_controls(args)


if __name__ == "__main__":
    main()
