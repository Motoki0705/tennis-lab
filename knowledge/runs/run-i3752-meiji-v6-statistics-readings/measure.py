"""Measure strict compatibility and practical policy changes."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import src.tennis_scene.analytics.statistics as statistics
from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.db.statistics import read_statistics_tables
from src.tennis_scene.analytics.export import json_export_bytes
from src.tennis_scene.analytics.outcome_gt.vocabulary import TERMINAL_GT_V2_SHA256
from src.tennis_scene.analytics.point_outcome.sequence.meiji import V6_MANIFEST
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy


def sample_record(sample):
    """Keep the reducer's membership, contribution and evidence for each unit."""
    return {
        "id": sample.id,
        "numerator_ids": sample.numerator_ids,
        "measurement": sample.measurement,
        "reason": sample.reason,
        "excluded": sample.excluded,
        "route": sample.route,
        "number_basis": sample.number_basis,
        "sources": sorted(set(sample.practical_sources)),
        "shots": sample.shots,
        "points": sample.points,
        "attempts": sample.attempts,
    }


def run_mode(mode, output, policy_path, baseline, match, owner):
    options = {}
    if policy_path is not None:
        from src.tennis_scene.analytics.facts.policy import FactPolicy
        from src.tennis_scene.analytics.facts.reader import statistics_ledger

        options["fact_policy"] = FactPolicy.load(policy_path.read_bytes())
    outcome_gt = (
        OutcomeGtPolicy.from_args(
            TERMINAL_GT_V2_SHA256, ("human_reviewed", "human_corrected"), "high"
        )
        if mode == "reviewed_sequence"
        else None
    )
    db = analytics_engine()
    with db.connect() as connection:
        connection.execution_options(
            isolation_level="REPEATABLE READ", postgresql_readonly=True
        )
        assert (
            connection.exec_driver_sql("SHOW transaction_read_only").scalar_one()
            == "on"
        )
        tables, policy = read_statistics_tables(
            connection, match, owner, mode, None, outcome_gt, V6_MANIFEST
        )
        if policy_path is not None:
            options["ledger"] = statistics_ledger(tables, policy)
    db.dispose()
    # Both aggregators read the same input snapshot. Use one generation label so
    # the comparison measures statistics and their evidence independently of the version.
    generation = "meiji-v6-readings-comparison"

    output.mkdir(parents=True, exist_ok=True)
    estimate = statistics._practical_estimate
    trace_path = output / f"{mode}-samples.jsonl.gz"
    sample_rows = 0
    with (
        trace_path.open("wb") as raw,
        gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=3
        ) as trace,
    ):

        def capture(definition, samples, *args):
            nonlocal sample_rows
            samples = tuple(samples)
            result = estimate(definition, samples, *args)
            line = json.dumps(
                [sample_record(sample) for sample in samples],
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
            trace.write((line + "\n").encode("utf-8"))
            sample_rows += 1
            return result

        statistics._practical_estimate = capture
        try:
            _, cells = statistics.aggregate_statistics(
                tables, generation=generation, input_policy=policy, **options
            )
        finally:
            statistics._practical_estimate = estimate
    results = [cell.record.to_record() for cell in cells]
    assert len(results) == sample_rows
    (output / f"{mode}-statistics.json").write_bytes(json_export_bytes(results))
    if baseline is not None:
        from interventions import measure_interventions

        counterfactuals = measure_interventions(
            tables,
            options["ledger"],
            policy,
            options["fact_policy"],
            json.loads(baseline.read_bytes()),
            results,
        )
        (output / f"{mode}-interventions.json").write_text(
            json.dumps(counterfactuals, ensure_ascii=False, indent=2) + "\n"
        )
    print(mode, len(results), "cells captured", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("reviewed_sequence", "annotated_sequence", "auto")
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--fact-policy", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--match-context", type=int, default=1)
    parser.add_argument("--owner-team", type=int, default=1)
    args = parser.parse_args()
    if args.baseline is not None and args.fact_policy is None:
        parser.error("--baseline requires --fact-policy")
    run_mode(
        args.mode,
        args.output,
        args.fact_policy,
        args.baseline,
        args.match_context,
        args.owner_team,
    )
