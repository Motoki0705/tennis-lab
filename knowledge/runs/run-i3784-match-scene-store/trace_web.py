"""Record the inputs to the positioning and Web-list fingerprints."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from sqlalchemy import select

from src.tennis_scene.analytics.db import statistics
from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.db.models import MatchContext
from src.tennis_scene.analytics.export import json_export_sha256
from src.tennis_scene.analytics.metrics import REVIEWED_SEQUENCE
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy
from src.tennis_web.backend import match_list


def trace(directory: Path) -> dict:
    report = json.loads((directory / "statistics.json").read_bytes())
    stored = json.loads((directory / "positioning.json").read_bytes())
    head = (directory / "implementation-head").read_text().strip()
    policy = OutcomeGtPolicy.from_json(report["outcome_gt_policy"])
    if policy is None:
        raise ValueError("Expected a reviewed outcome policy")
    engine = analytics_engine()
    try:
        with engine.connect().execution_options(postgresql_readonly=True) as connection:
            table = MatchContext.__table__
            match = dict(connection.execute(
                select(table).where(table.c.id == report["match_context_id"])
            ).mappings().one())
            tables, input_policy = statistics.read_statistics_tables(
                connection, match["id"], match["owner_team_id"], REVIEWED_SEQUENCE,
                None, policy, report["manifest_sha256"],
            )
            encoded = []
            with patch.object(match_list, "sha256", side_effect=lambda raw: encoded.append(raw) or sha256(raw)):
                projection = match_list.projection_version(match_list.registered_c16().keys())
            [projection_preimage] = encoded
            revision = match_list.input_revision(connection, match, REVIEWED_SEQUENCE, policy.gt_sha256, projection)
            fingerprints = match_list.input_fingerprints(
                connection, match, REVIEWED_SEQUENCE, policy.gt_sha256, revision["tables"].keys()
            )
            scopes, _, _ = match_list._input_scopes(REVIEWED_SEQUENCE, True)
            parameters = match_list._revision_params(match, policy.gt_sha256)
            inventories = {
                table.name: connection.execute(
                    select(table.c.id).where(table.c.owner_team_id == parameters["owner"], condition)
                    .order_by(table.c.id), parameters,
                ).scalars().all()
                for table, condition in scopes if table.name in revision["tables"]
            }
    finally:
        engine.dispose()

    captures = []

    def capture(value):
        captures.append(value)
        return json_export_sha256(value)

    with patch.object(statistics, "json_export_sha256", side_effect=capture):
        digest = statistics.positioning_input_sha256(tables, input_policy)
    [preimage] = captures
    [sequence] = preimage["inputs"]["match_sequence_runs"]
    if sequence["source_head"] != head or digest != stored["input_sha256"]:
        raise ValueError("Positioning does not match its exact inputs or checkout HEAD")
    return {
        "head": head,
        "positioning": {
            "sha256": digest,
            **{key: value for key, value in preimage.items() if key != "inputs"},
            "inputs": {
                name: {"rows": len(rows), "sha256": json_export_sha256(rows)}
                for name, rows in preimage["inputs"].items()
            },
            "sequence_field_sha256": {key: json_export_sha256(value) for key, value in sequence.items()},
        },
        "projection": {
            "terms": projection_preimage.decode().splitlines(),
            "revision": revision,
            "fingerprints": fingerprints,
            "inventories": inventories,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(trace(parser.parse_args().directory), sort_keys=True, indent=2))
