"""Capture the paired DB inputs, fact ledger and metric cells for the V6 comparison."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.db.statistics import (
    PRACTICAL_STATISTICS_VERSION,
    _fingerprint,
    read_statistics_tables,
)
from src.tennis_scene.analytics.export import export_records, json_export_bytes
from src.tennis_scene.analytics.facts.reader import read_facts
from src.tennis_scene.analytics.outcome_gt.vocabulary import TERMINAL_GT_V2_SHA256
from src.tennis_scene.analytics.point_outcome.sequence.meiji import V6_MANIFEST
from src.tennis_scene.analytics.statistics import aggregate_statistics
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy


def save(path: Path, value: object) -> None:
    path.write_bytes(json_export_bytes(value))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reviewed_sequence", "auto", "gt"))
    parser.add_argument("match_id", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ledger-policy", type=Path)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    gt = (
        OutcomeGtPolicy.from_args(TERMINAL_GT_V2_SHA256, ("human_reviewed", "human_corrected"), "high")
        if args.mode == "reviewed_sequence" else None
    )
    engine = analytics_engine()
    with engine.connect() as connection:
        connection.execution_options(isolation_level="REPEATABLE READ", postgresql_readonly=True)
        if args.mode == "gt":
            records = export_records(connection, match_context_id=args.match_id, owner_team_id=1,
                                     include_metric_snapshots=False, include_outcome_gt=False)
            clips = [clip for clip in records["clips"] if clip["split"] in ("train", "val")]
            selected = {clip["id"] for clip in clips}
            save(output / "tables.json", {
                "clips": clips,
                **{name: [row for row in records[name] if row["clip_id"] in selected]
                   for name in ("team_pair_assignments", "player_identity_maps")},
            })
            return
        tables, input_policy = read_statistics_tables(connection, args.match_id, 1, args.mode, None, gt, V6_MANIFEST)
        facts = read_facts(connection, match_context_id=args.match_id, owner_team_id=1)
    engine.dispose()
    save(output / "facts.json", facts.to_record())
    if args.ledger_policy:
        from src.tennis_scene.analytics.facts.policy import FactPolicy
        from src.tennis_scene.analytics.facts.reader import statistics_ledger

        ledger = statistics_ledger(tables, input_policy)
        fact_policy = FactPolicy.load(args.ledger_policy.read_bytes())
        kwargs = {"ledger": ledger, "fact_policy": fact_policy}
        save(output / "statistics-facts.json", ledger.to_record())
    else:
        kwargs = {}
    generation = _fingerprint(tables, input_policy, version=PRACTICAL_STATISTICS_VERSION)
    _, cells = aggregate_statistics(tables, generation=generation, input_policy=input_policy, **kwargs)
    save(output / "statistics.json", [cell.record.to_record() for cell in cells])
    save(output / "tables.json", {name: tables[name] for name in (
        "clips", "points", "ball_events", "shot_attributions", "serve_attempts",
        "team_pair_assignments", "player_identity_maps", "ingest_runs",
    )})


if __name__ == "__main__":
    main()
