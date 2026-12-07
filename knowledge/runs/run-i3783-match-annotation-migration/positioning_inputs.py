"""Account for the positioning fingerprint across the two earlier Web builds."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from unittest.mock import patch

from sqlalchemy import select

from src.tennis_scene.analytics.db import statistics
from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.db.models import MatchContext
from src.tennis_scene.analytics.export import json_export_sha256
from src.tennis_scene.analytics.metrics import REVIEWED_SEQUENCE
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy

_OBSERVED = {
    "a00d8fbfbe2e17401d19716933912056106aa126":
        "eb0e2c77300511ebc693fcd1dd29dbfa44ffbe332aed6c3f8a8b3781589a539c",
    "c42183e2ff2ba05252255431180e2531573b8149":
        "25a275abc0dd1ffc2360019643143b2ecbad1e48495c405fe4bd57405a652ae1",
}
_TABLE = "match_sequence_runs"


def trace(run: Path) -> dict:
    current_head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    ingest = json.loads((run / "ingest.json").read_bytes())
    outcome = json.loads((run / "outcome-gt.json").read_bytes())
    results = json.loads((run / "statistics.json").read_bytes())
    stored = json.loads((run / "positioning.json").read_bytes())
    match_id = ingest["match_context_id"]
    gt_policy = OutcomeGtPolicy.from_json(results["outcome_gt_policy"])
    if gt_policy is None or gt_policy.gt_sha256 != outcome["gt_sha256"]:
        raise ValueError("The statistics receipt does not identify the selected outcome GT")

    engine = analytics_engine()
    try:
        with engine.connect().execution_options(postgresql_readonly=True) as connection:
            owner = connection.execute(
                select(MatchContext.owner_team_id).where(MatchContext.id == match_id)
            ).scalar_one()
            tables, policy = statistics.read_statistics_tables(
                connection, match_id, owner, REVIEWED_SEQUENCE, None, gt_policy,
                outcome["release_manifest_sha256"],
            )
    finally:
        engine.dispose()

    seen = []

    def capture(payload: dict) -> str:
        seen.append(payload)
        return json_export_sha256(payload)

    # Capture the preimage from the production fingerprint function.
    with patch.object(statistics, "json_export_sha256", side_effect=capture):
        current_digest = statistics.positioning_input_sha256(tables, policy)
    [payload] = seen
    [sequence] = payload["inputs"][_TABLE]
    if sequence["source_head"] != current_head or current_digest != stored["input_sha256"]:
        raise ValueError("The positioning receipt does not match the current inputs or build HEAD")

    historical = {}
    for head, observed in _OBSERVED.items():
        revised = [{**sequence, "source_head": head}]
        candidate = {**payload, "inputs": {**payload["inputs"], _TABLE: revised}}
        recomputed = json_export_sha256(candidate)
        if recomputed != observed:
            raise ValueError(f"The Web build at {head} differs in more than match_sequence_runs.source_head")
        historical[head] = {
            "observed_sha256": observed, "recomputed_sha256": recomputed,
            "sequence_table_sha256": json_export_sha256(revised),
        }
    return {
        "current_head": current_head, "current_input_sha256": current_digest,
        "positioning_version": payload["version"], "input_policy": payload["input_policy"],
        "definitions": payload["definitions"],
        "only_changed_field": f"{_TABLE}.source_head",
        "historical": historical,
        "inputs": {
            name: {
                "rows": len(records), "sha256": json_export_sha256(records),
                "byte_identical_across_heads": name != _TABLE,
            }
            for name, records in payload["inputs"].items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(trace(args.run), indent=2, sort_keys=True))
