"""Measure strict compatibility and practical policy changes."""

from __future__ import annotations

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path

import src.tennis_scene.analytics.statistics as statistics
from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.db.statistics import read_statistics_tables
from src.tennis_scene.analytics.export import json_export_bytes
from src.tennis_scene.analytics.outcome_gt.vocabulary import TERMINAL_GT_V2_SHA256
from src.tennis_scene.analytics.point_outcome.sequence.meiji import V6_MANIFEST
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy


def strict_record(row):
    filters = row["filters"].copy()
    evidence = filters["confirmation_evidence"].copy()
    evidence.pop("practical_estimate")
    filters["confirmation_evidence"] = evidence
    return {**row, "filters": filters}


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
    receipt = json.loads(Path(__file__).with_name("receipts.json").read_bytes())
    expected = receipt["modes"][mode]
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
    generation = expected["baseline_generation"]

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
    assert len(results) == sample_rows == expected["strict_cells"]["cells"]
    serialized = json_export_bytes(results)
    if policy_path is None:
        assert sha256(serialized).hexdigest() == expected["old_sha256"]["statistics"]
    strict = json_export_bytes([strict_record(row) for row in results])
    assert sha256(strict).hexdigest() == expected["strict_cells"]["sha_before"]
    (output / f"{mode}-statistics.json").write_bytes(serialized)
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
    print(mode, len(results), "strict cells match", flush=True)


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
    if (args.fact_policy is None) != (args.baseline is None):
        parser.error("--fact-policy and --baseline must be supplied together")
    run_mode(
        args.mode,
        args.output,
        args.fact_policy,
        args.baseline,
        args.match_context,
        args.owner_team,
    )
