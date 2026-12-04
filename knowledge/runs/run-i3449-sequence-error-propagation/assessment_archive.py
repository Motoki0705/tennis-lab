"""Verify the two read-only replay archives before any reference is opened."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from degraded import C22_CONDITIONS_SHA256
from execution import fixed_bytes
from pilot import Condition
from sqlalchemy import Connection

from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.point_outcome.sequence.baseline import BASELINE_VERSION
from src.tennis_scene.analytics.point_outcome.sequence.meiji import V6_MANIFEST
from src.tennis_scene.analytics.point_outcome.sequence.projection import ESTIMATOR

RUN = Path(__file__).resolve().parent
METHODS = (ESTIMATOR, BASELINE_VERSION)
ARCHIVES = {
    "development": ("development-stopped-replay.json", "failed"),
    "development-e4-recovery": ("development-recovery.json", "passed"),
}
Row = dict[str, Any]


@dataclass(frozen=True)
class SavedCondition:
    case: Condition
    archive: str
    directory: Path
    receipt_sha256: str
    receipt: Row
    edits_sha256: str
    owner_team_id: int

    def predictions(self, method: str) -> Row:
        return json.loads(
            fixed_bytes(
                self.directory / f"{method}-points.json",
                self.receipt["methods"][method]["predictions_sha256"],
            )
        )

    def edits(self) -> Row:
        return json.loads(fixed_bytes(self.directory / "edits.json", self.edits_sha256))


def read_only(db: Connection) -> None:
    db.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")


def _database_scopes(db: Connection) -> dict[int, Row]:
    rows = db.exec_driver_sql(
        """
        WITH generations AS (
            SELECT match_context_id, count(*) AS cells,
                   count(DISTINCT filters->>'generation') AS generations,
                   min(filters->>'generation') AS generation,
                   bool_and(filters->>'generation' IS NOT NULL AND NOT archived) AS active,
                   count(DISTINCT filters->>'comparison_estimator') AS estimators,
                   min(filters->>'comparison_estimator') AS estimator
            FROM metric_snapshots GROUP BY match_context_id
        )
        SELECT s.id, m.id AS context, m.ingest_run_id, s.owner_team_id,
               s.estimator, s.source_head, s.input_pins, s.input_sha256, s.result_sha256,
               i.v4_manifest_sha256, i.projects_json_sha256,
               i.summary_json->>'comparison_estimator' AS ingest_estimator,
               g.cells, g.generations, g.generation, g.active, g.estimators,
               g.estimator AS metrics_estimator
        FROM match_contexts m
        LEFT JOIN match_sequence_runs s ON s.match_context_id = m.id
        JOIN ingest_runs i ON i.id = m.ingest_run_id
        LEFT JOIN generations g ON g.match_context_id = m.id
        """
    ).mappings()
    scopes: dict[int, Row] = {}
    for row in rows:
        key = row["id"]
        if key is None or key in scopes:
            raise ValueError("The archive contains a missing or repeated DB scope")
        scopes[key] = dict(row)
    return scopes


def _verify_scope(
    scope: Row, method: str, item: Row, receipt: Row, head: str, edits: Row
) -> None:
    evidence = item["evidence"]
    pins = scope["input_pins"]
    base_pins = {
        key: value
        for key, value in pins.items()
        if key not in ("comparison_observation_sha256", "c16")
    }
    edits_hash = digest_json(
        {"inputs": base_pins, "condition": receipt["condition"], "clips": edits}
    )
    expected = item["scope"]
    if (
        scope["estimator"] != method
        or scope["ingest_estimator"] != method
        or scope["metrics_estimator"] != method
        or scope["estimators"] != 1
        or scope["source_head"] != head
        or scope["v4_manifest_sha256"] != V6_MANIFEST
        or scope["projects_json_sha256"] is not None
        or scope["context"] != expected["match_context_id"]
        or scope["ingest_run_id"] != expected["ingest_run_id"]
        or scope["result_sha256"] != expected["result_sha256"]
        or scope["cells"] != evidence["cells"]
        or scope["generations"] != 1
        or scope["generation"] != evidence["statistics_generation"]
        or not scope["active"]
        or not edits_hash
        == pins["comparison_observation_sha256"]
        == receipt["observation_sha256"]
        == evidence["stored_observation_sha256"]
        or pins["c16"] != receipt["player_evidence_sha256"]
        or item["consumed_observation_contents_sha256"]
        != evidence["verified_observation_contents_sha256"]
    ):
        raise ValueError(
            f"Saved scope does not match its receipt: {method}, {expected}"
        )


def read_inventory(
    connections: Mapping[str, Connection],
    root: Path,
    cases: tuple[Condition, ...],
) -> tuple[dict[str, SavedCondition], Row]:
    planned = {case.label: case for case in cases}
    if set(connections) != ARCHIVES.keys() or len(cases) != len(planned):
        raise ValueError("Expected two archives and a unique list of conditions")
    saved = {}
    database_evidence = {}
    for name, (locked_replay, expected_status) in ARCHIVES.items():
        directory = root / name
        replay_path = directory / "replay.json"
        replay_hash = sha256((RUN / locked_replay).read_bytes()).hexdigest()
        replay = json.loads(fixed_bytes(replay_path, replay_hash))
        if (
            replay["status"] != expected_status
            or replay["c22_conditions_sha256"] != C22_CONDITIONS_SHA256
        ):
            raise ValueError(f"Invalid replay archive: {name}")
        db = connections[name]
        scopes = _database_scopes(db)
        (owner,) = {scope["owner_team_id"] for scope in scopes.values()}
        cell_count = sum(scope["cells"] or 0 for scope in scopes.values())
        groups = replay["conditions"]
        for record in groups:
            label = record["condition"]
            if label in saved or label not in planned:
                raise ValueError(f"Duplicate or unregistered saved condition: {label}")
            case_dir = directory / label
            receipt_sha = record["receipt_sha256"]
            receipt = json.loads(fixed_bytes(case_dir / "condition.json", receipt_sha))
            if (
                receipt["condition"] != asdict(planned[label])
                or set(receipt["methods"]) != set(METHODS)
                or receipt["observation_sha256"] != record["observation_sha256"]
                or "error" in receipt
            ):
                raise ValueError(f"Incomplete or different condition: {label}")
            edit_bytes = (case_dir / "edits.json").read_bytes()
            edits = json.loads(edit_bytes)
            obs = {
                item["consumed_observation_contents_sha256"]
                for item in receipt["methods"].values()
            }
            if len(obs) != 1 or len(edits) != 69:
                raise ValueError(
                    f"The two estimators did not share 69 edited clips: {label}"
                )
            edits_sha = sha256(edit_bytes).hexdigest()
            recovered = receipt.get("recovery_input_hashes")
            if recovered is not None and (
                recovered != replay["recovery"]["expected_input_hashes"]
                or recovered["edits_sha256"] != edits_sha
            ):
                raise ValueError(f"The recovered condition input pins differ: {label}")
            for method, item in receipt["methods"].items():
                seq_id = item["scope"]["sequence_run_id"]
                scope = scopes.pop(seq_id, None)
                if scope is None:
                    raise ValueError(
                        f"Missing or duplicate scope: {name}/{label}/{method}"
                    )
                _verify_scope(scope, method, item, receipt, replay["head"], edits)
                fixed_bytes(
                    case_dir / f"{method}-points.json", item["predictions_sha256"]
                )
                fixed_bytes(
                    case_dir / f"{method}-statistics.json", item["statistics_sha256"]
                )
            saved[label] = SavedCondition(
                planned[label], name, case_dir, receipt_sha, receipt, edits_sha, owner
            )
        if scopes:
            raise ValueError(f"Unexpected scopes in {name}: {sorted(scopes)}")
        database_evidence[name] = {
            "replay_sha256": replay_hash,
            "head": replay["head"],
            "conditions": len(groups),
            "scopes": len(groups) * len(METHODS),
            "statistics_cells": cell_count,
            "postgres_version": db.exec_driver_sql("SHOW server_version").scalar_one(),
            "migration": db.exec_driver_sql(
                "SELECT version_num FROM alembic_version"
            ).scalar_one(),
            "database_bytes": db.exec_driver_sql(
                "SELECT pg_database_size(current_database())"
            ).scalar_one(),
        }
    if set(saved) != set(planned):
        raise ValueError(f"Missing conditions: {sorted(planned.keys() - saved.keys())}")
    evidence = {
        "databases": database_evidence,
        "conditions": {
            label: {
                "archive": row.archive,
                "receipt_sha256": row.receipt_sha256,
                "edits_sha256": row.edits_sha256,
            }
            for label, row in saved.items()
        },
    }
    return saved, evidence
