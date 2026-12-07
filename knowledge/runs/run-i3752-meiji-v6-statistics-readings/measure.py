"""Capture the practical samples that contributed to each comparison cell."""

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


def run_mode(mode, output, policy_path, match, owner):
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

    original_cell = statistics._cell
    original_estimate = statistics._practical_estimate
    traces = []

    def capture_estimate(definition, samples, *args):
        "Record the exact samples delivered to the practical evidence reducer."
        samples = tuple(samples)
        result = original_estimate(definition, samples, *args)
        traces[-1].extend(
            [
                sample.id,
                list(sample.numerator_ids),
                sample.measurement,
                list(sample.shots),
                list(sample.points),
                list(sample.attempts),
                list(sample.practical_sources),
                sample.route,
                sample.geometry_line_call is not None,
            ]
            for sample in samples
            if sample.numerator_ids is not None
        )
        return result

    def capture_cell(*args, **kwargs):
        traces.append([])
        return original_cell(*args, **kwargs)

    try:
        statistics._cell = capture_cell
        statistics._practical_estimate = capture_estimate
        _, cells = statistics.aggregate_statistics(
            tables, generation=generation, input_policy=policy, **options
        )
    finally:
        statistics._cell = original_cell
        statistics._practical_estimate = original_estimate
    results = [cell.record.to_record() for cell in cells]
    assert len(traces) == len(results) == expected["strict_cells"]["cells"]
    serialized = json_export_bytes(results)
    if policy_path is None:
        assert sha256(serialized).hexdigest() == expected["old_sha256"]["statistics"]
    strict = json_export_bytes([strict_record(row) for row in results])
    assert sha256(strict).hexdigest() == expected["strict_cells"]["sha_before"]
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{mode}-statistics.json").write_bytes(serialized)
    with gzip.GzipFile(
        str(output / f"{mode}-samples.jsonl.gz"), "wb", mtime=0
    ) as stream:
        for values in traces:
            stream.write(
                json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode()
                + b"\n"
            )
    print(
        mode,
        len(results),
        "cells",
        sum(map(len, traces)),
        "resolved practical samples",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("reviewed_sequence", "annotated_sequence", "auto")
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--fact-policy", type=Path)
    parser.add_argument("--match-context", type=int, default=1)
    parser.add_argument("--owner-team", type=int, default=1)
    args = parser.parse_args()
    run_mode(
        args.mode, args.output, args.fact_policy, args.match_context, args.owner_team
    )
