"""Compute all cells from the dedicated V6 DB without persisting snapshots."""
from __future__ import annotations

import sys

from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.db.statistics import PRACTICAL_STATISTICS_VERSION, _fingerprint, read_statistics_tables
from src.tennis_scene.analytics.export import write_json
from src.tennis_scene.analytics.outcome_gt.vocabulary import TERMINAL_GT_V2_SHA256
from src.tennis_scene.analytics.point_outcome.sequence.meiji import V6_MANIFEST
from src.tennis_scene.analytics.statistics import aggregate_statistics
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy

mode = sys.argv[1]
match = int(sys.argv[2])
policy = (
    OutcomeGtPolicy.from_args(TERMINAL_GT_V2_SHA256, ("human_reviewed", "human_corrected"), "high")
    if mode == "reviewed_sequence" else None
)
engine = analytics_engine()
with engine.connect() as connection:
    connection.execution_options(isolation_level="REPEATABLE READ", postgresql_readonly=True)
    tables, inputs = read_statistics_tables(connection, match, 1, mode, None, policy, V6_MANIFEST)
engine.dispose()
fingerprint = _fingerprint(tables, inputs, version=PRACTICAL_STATISTICS_VERSION)
_, cells = aggregate_statistics(tables, generation=fingerprint, input_policy=inputs)
write_json(sys.stdout, [cell.record.to_record() for cell in cells])
