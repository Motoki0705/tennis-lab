"""Compare the verified positioning inputs with the initial migration build."""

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

    legacy = json.loads(Path(__file__).with_name("positioning-inputs.json").read_bytes())
    if payload["inputs"].keys() != legacy["inputs"].keys():
        raise ValueError("The positioning input tables differ from the initial migration comparison")
    inputs = {
        name: {"rows": len(records), "sha256": json_export_sha256(records)}
        for name, records in payload["inputs"].items()
    }
    changed = {
        name: {"before": legacy["inputs"][name]["sha256"], "after": details["sha256"]}
        for name, details in inputs.items()
        if legacy["inputs"][name]["sha256"] != details["sha256"]
    }
    return {
        "current_head": current_head, "current_input_sha256": current_digest,
        "positioning_version": payload["version"], "input_policy": payload["input_policy"],
        "definitions": payload["definitions"], "initial_comparison_head": legacy["current_head"],
        "changed_inputs": changed, "historical": legacy["historical"], "inputs": inputs,
        "initial_input_policy": legacy["input_policy"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(trace(args.run), indent=2, sort_keys=True))
