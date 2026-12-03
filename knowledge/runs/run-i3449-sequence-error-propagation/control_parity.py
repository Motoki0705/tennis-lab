"""Verify the C15, C18 and C21 controls using observations alone."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from contextlib import redirect_stdout
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from runpy import run_path
from time import monotonic
from typing import Any

from execution import (
    DPBudget,
    check_space,
    database_space,
    fixed_bytes,
    guard_reference_files,
)

C15_HEAD = "726fe7520e99386c1712ec7d6516d3a28d677f0f"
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


def compare_controls(args: argparse.Namespace) -> None:
    from alembic import command
    from sqlalchemy import insert

    from src.tennis_scene.analytics.__main__ import main as analytics
    from src.tennis_scene.analytics.comparison.sequence_baseline import (
        project_score_prefix,
    )
    from src.tennis_scene.analytics.db.connection import (
        analytics_engine,
        migration_config,
    )
    from src.tennis_scene.analytics.db.models import Base
    from src.tennis_scene.analytics.db.statistics import generate_statistics
    from src.tennis_scene.analytics.export import write_json
    from src.tennis_scene.analytics.ingest.sequence_store import (
        SequenceComparison,
        persist_annotated_sequence,
    )
    from src.tennis_scene.analytics.metrics import ANNOTATED_SEQUENCE
    from src.tennis_scene.analytics.point_outcome.inputs import digest_json
    from src.tennis_scene.analytics.point_outcome.sequence.baseline import (
        BASELINE_VERSION,
        infer_baseline,
    )
    from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
        V6_IDENTITY_LINKS,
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

    output = args.output
    output.mkdir(parents=True)
    started = monotonic()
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
        "status": "running",
    }
    engine = analytics_engine()
    dp_usage = None
    try:
        report["initial_space"] = database_space(engine, args.compose_project, output)
        check_space(report["initial_space"], 2 * C21_DB_BYTES)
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
        baseline = infer_baseline(observed.match)
        old = frozen_baseline(args.meiji, output)
        current = _baseline_bytes(baseline)
        (output / "c15-fixed.json").write_bytes(old)
        (output / "c15-current.json").write_bytes(current)
        report["c15"] = {
            "fixed_head": C15_HEAD,
            "fixed_sha256": sha256(old).hexdigest(),
            "current_sha256": sha256(current).hexdigest(),
            "point_candidates": sum(len(clip.points) for clip in baseline.clips),
            "stops": [
                [clip.clip_id, step.hold_reason]
                for clip in baseline.clips
                for step in clip.steps
                if step.hold_reason not in (None, "score_chain_interrupted")
            ],
        }
        if old != current:
            raise ValueError("Unedited C15 prediction differs from its fixed output")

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
                    observed.match, evidence, check_budget=budget.check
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

        root = args.meiji / "benchmarks/multiview-v6"
        links = root.with_name("multiview-v6-identity") / V6_MANIFEST / "match_default"

        def statistics(scope: dict, name: str, estimator: str | None = None) -> dict:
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

        fresh = statistics(receipt, "c21")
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

        space = database_space(engine, args.compose_project, output)
        report["dp_space"] = space
        check_space(space, C21_DB_BYTES)
        legacy_projection = project_score_prefix(observed.match, baseline)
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
        legacy = statistics(old_scope, "c15", BASELINE_VERSION)
        report["c15"]["projection_sha256"] = old_scope["result_sha256"]
        report["c15"]["cells"] = len(legacy["metric_snapshots"])
        report["final_space"] = database_space(engine, args.compose_project, output)
        check_space(report["final_space"], 0)
        report["status"] = "passed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        raise
    finally:
        report["wall_seconds"] = monotonic() - started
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
