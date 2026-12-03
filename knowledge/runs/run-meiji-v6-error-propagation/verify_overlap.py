"""Check C17's historical B measurements against the first C22 conditions."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any

from audit_persisted import reference_points, score_points, stored_points
from pilot import RUN as PILOT
from pilot import Condition
from sqlalchemy import Connection, Engine
from verify_b_results import (
    SECTIONS,
    canonical,
    first_difference,
    normalize,
    score_by_case,
)

from src.tennis_scene.analytics.comparison.report import compare_cells
from src.tennis_scene.analytics.comparison.stream_evidence import (
    EvidenceReference,
    ExcludedUnitReferences,
    read_excluded_unit_references,
    read_stream_fingerprints,
    resolve_stream_evidence,
)
from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.point_outcome.auto_point import BOUNDARY_KINDS
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy


@dataclass
class ScopeReferences:
    streams: dict[int, EvidenceReference] = field(default_factory=dict)
    excluded_units: ExcludedUnitReferences = field(default_factory=dict)

    def extend(self, other: ScopeReferences) -> None:
        if self.streams.keys() & other.streams.keys():
            raise ValueError("Comparison scopes share a database stream ID")
        self.streams.update(other.streams)
        for unit, incoming in other.excluded_units.items():
            refs = self.excluded_units.setdefault(unit, {})
            if refs.keys() & incoming.keys():
                raise ValueError(f"Comparison scopes share a database {unit} ID")
            refs.update(incoming)


def _scope_references(
    connection: Connection,
    case_label: str,
    document: dict[str, Any],
) -> ScopeReferences:
    references = ScopeReferences()
    for boundary in BOUNDARY_KINDS:
        context = document["contexts"][boundary]
        scope = (
            connection.exec_driver_sql(
                """
            SELECT m.owner_team_id, r.id AS ingest_run_id,
                   r.summary_json->>'condition_sha256' AS condition_sha256,
                   r.summary_json#>>'{point_inference,boundaries}' AS boundaries
            FROM match_contexts m JOIN ingest_runs r ON r.id = m.ingest_run_id
            WHERE m.id = %s
            """,
                (context["match_context_id"],),
            )
            .mappings()
            .one_or_none()
        )
        if scope is None or (
            scope["ingest_run_id"],
            scope["condition_sha256"],
            scope["boundaries"],
        ) != (context["ingest_run_id"], document["condition_sha256"], boundary):
            raise ValueError(f"Stream evidence scope mismatch: {case_label} {boundary}")
        fingerprints = read_stream_fingerprints(
            connection,
            match_context_id=context["match_context_id"],
            owner_team_id=scope["owner_team_id"],
        )
        if (
            len(fingerprints) != len(document["diagnostic_by_clip"])
            or {value[0] for value in fingerprints.values()}
            != document["diagnostic_by_clip"].keys()
        ):
            raise ValueError(
                f"Stream evidence inventory mismatch: {case_label} {boundary}"
            )
        excluded = read_excluded_unit_references(
            connection,
            match_context_id=context["match_context_id"],
            owner_team_id=scope["owner_team_id"],
        )
        references.extend(
            ScopeReferences(
                {
                    key: (case_label, boundary, *value)
                    for key, value in fingerprints.items()
                },
                {
                    unit: {
                        key: (case_label, boundary, *value)
                        for key, value in units.items()
                    }
                    for unit, units in excluded.items()
                },
            )
        )
    return references


class OverlapCheck:
    def __init__(
        self, control_directory: Path, settings: dict[str, Any], receipt: dict[str, Any]
    ):
        reference_engine = analytics_engine(os.environ["C22_REFERENCE_DATABASE_URL"])
        policy = OutcomeGtPolicy.from_json(settings["terminal_gt_policy"])
        if policy is None:
            raise ValueError(
                "The frozen C14 point reference requires an explicit policy"
            )
        try:
            with reference_engine.connect().execution_options(
                postgresql_readonly=True,
                isolation_level="REPEATABLE READ",
            ) as reference:
                self.points = reference_points(
                    reference,
                    control_directory,
                    policy,
                    settings["projects_sha256"],
                )
        finally:
            reference_engine.dispose()
        self.archived = receipt["archive"]["raw_results_sha256"]
        self.sections = json.loads((PILOT / "b-invariance.json").read_bytes())
        self.scores = score_by_case(PILOT / "misconfirmation.csv")
        self.archive_dir = Path(os.environ["C22_C17_ARCHIVE"])
        self.archive_engine = analytics_engine(os.environ["C22_C17_DATABASE_URL"])
        self.archive_control = self._read_archive("B-control-0-s42.json")

    def close(self) -> None:
        self.archive_engine.dispose()

    def _read_archive(self, filename: str) -> dict[str, Any]:
        raw = (self.archive_dir / filename).read_bytes()
        if sha256(raw).hexdigest() != self.archived[filename]:
            raise ValueError(f"C17 archive changed after its start check: {filename}")
        return json.loads(raw)

    def verify(
        self,
        case: Condition,
        document: dict[str, Any],
        control: dict[str, Any],
        engine: Engine,
    ) -> dict[str, Any]:
        filename = f"{case.label}.json"
        archived = self._read_archive(filename)
        comparable = dict(
            document,
            comparison={
                boundary: compare_cells(
                    {"control": control["indexes"][boundary], "condition": index}
                )
                for boundary, index in document["indexes"].items()
            },
        )

        with (
            self.archive_engine.connect().execution_options(
                postgresql_readonly=True,
                isolation_level="REPEATABLE READ",
            ) as archive_connection,
            engine.connect().execution_options(
                postgresql_readonly=True,
                isolation_level="REPEATABLE READ",
            ) as connection,
        ):
            old_references = _scope_references(archive_connection, case.label, archived)
            new_references = _scope_references(connection, case.label, document)
            if case.label != "B-control-0-s42":
                old_references.extend(
                    _scope_references(
                        archive_connection, "B-control-0-s42", self.archive_control
                    )
                )
                new_references.extend(
                    _scope_references(connection, "B-control-0-s42", control)
                )
            archived_streams = set(old_references.streams.values())
            current_streams = set(new_references.streams.values())
            if archived_streams != current_streams:
                old = sorted(archived_streams - current_streams)
                new = sorted(current_streams - archived_streams)
                raise ValueError(
                    f"C17 B stream content differs: {case.label} "
                    f"archived {len(old)} {old[:3]}; current {len(new)} {new[:3]}"
                )

            signatures = {}
            for field in SECTIONS:
                raw_reference = normalize(archived[field])
                if (
                    sha256(canonical(raw_reference).encode()).hexdigest()
                    != self.sections[filename][field]
                ):
                    raise ValueError(
                        f"C17 B canonical archive differs: {case.label} {field}"
                    )
                old_value = resolve_stream_evidence(
                    archived[field],
                    old_references.streams,
                    old_references.excluded_units,
                )
                new_value = resolve_stream_evidence(
                    comparable[field],
                    new_references.streams,
                    new_references.excluded_units,
                )
                if old_value != new_value:
                    where = ".".join(first_difference(old_value, new_value))
                    raise ValueError(
                        f"C17 B parity failed: {case.label} {field} {where}"
                    )
                signatures[field] = sha256(canonical(new_value).encode()).hexdigest()

            boundary_scores = {}
            for boundary in BOUNDARY_KINDS:
                points, _ = stored_points(connection, document, boundary, self.points)
                score, _ = score_points(boundary, self.points, points)
                fields = {
                    **asdict(case),
                    "boundary": boundary,
                    **score,
                }
                values = {
                    key: "" if value is None else str(value)
                    for key, value in fields.items()
                }
                expected = self.scores[
                    case.axis, values["strength"], values["seed"], boundary
                ]
                if values != expected:
                    where = ".".join(first_difference(expected, values))
                    raise ValueError(
                        f"C17 B scoring parity failed: {case.label} {boundary} {where}"
                    )
                boundary_scores[boundary] = score

        return {
            "canonical_sha256": signatures,
            "stream_evidence_sha256": sha256(
                canonical(sorted(new_references.streams.values())).encode()
            ).hexdigest(),
            "archived_sha256": self.archived[filename],
            "scores": boundary_scores,
        }
