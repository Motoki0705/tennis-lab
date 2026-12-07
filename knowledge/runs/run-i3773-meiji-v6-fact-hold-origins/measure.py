"""Write canonical statistics cells from one prepared, read-only match snapshot."""

import sys
from pathlib import Path

from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.db.statistics import read_statistics_tables
from src.tennis_scene.analytics.export import json_export_bytes
from src.tennis_scene.analytics.facts.policy import FactPolicy
from src.tennis_scene.analytics.facts.reader import statistics_ledger
from src.tennis_scene.analytics.point_outcome.sequence.meiji import V6_MANIFEST
from src.tennis_scene.analytics.statistics import aggregate_statistics
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy


def measure(mode: str, policy_path: Path, gt_sha: str, output: Path) -> None:
    fact_policy = FactPolicy.load(policy_path.read_bytes())
    outcome_gt = (
        OutcomeGtPolicy.from_args(gt_sha, ("human_reviewed", "human_corrected"), "high")
        if mode == "reviewed_sequence"
        else None
    )
    engine = analytics_engine()
    try:
        with engine.connect().execution_options(
            isolation_level="REPEATABLE READ",
            postgresql_readonly=True,
        ) as connection:
            assert (
                connection.exec_driver_sql("SHOW transaction_read_only").scalar_one()
                == "on"
            )
            tables, policy = read_statistics_tables(
                connection,
                1,
                1,
                mode,
                None,
                outcome_gt,
                V6_MANIFEST,
            )
    finally:
        engine.dispose()
    _, cells = aggregate_statistics(
        tables,
        generation="meiji-v6-hold-origins",
        input_policy=policy,
        fact_policy=fact_policy,
        ledger=statistics_ledger(tables, policy),
    )
    output.write_bytes(json_export_bytes([cell.record.to_record() for cell in cells]))
    print(mode, len(cells), "statistics cells", flush=True)


if __name__ == "__main__":
    _, mode, policy, gt_sha, output = sys.argv
    measure(mode, Path(policy), gt_sha, Path(output))
