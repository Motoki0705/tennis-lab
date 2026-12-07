"""Look up the facts belonging to the rows selected for a statistics run."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.contracts import (
    Decision,
    FactKind,
    FactRecord,
    SourceKind,
)
from src.tennis_scene.analytics.facts.outcomes import POINT_FIELDS
from src.tennis_scene.analytics.facts.readings import AdoptedFact, FactReading


class StatisticsReading:
    def __init__(self, reading: FactReading, records: tuple[FactRecord, ...]) -> None:
        self.adopted = {entry.original.id: entry for entry in reading.records}
        self.records: dict[tuple[FactKind, str, int], list[FactRecord]] = defaultdict(list)
        for record in records:
            source = record.source
            self.records[record.kind, source.table, source.row_id].append(record)

    def fact(
        self, kind: FactKind, table: str, row_id: int, *, field: str | None = None,
    ) -> FactRecord | None:
        candidates = self.records.get((kind, table, row_id), [])
        matched = [row for row in candidates if field is None or row.source.field == field]
        if len(matched) > 1:
            raise ValueError(f"Multiple {kind} facts for {table}/{row_id}/{field}")
        return matched[0] if matched else None

    def admission(
        self, kind: FactKind, table: str, row_id: int, *, field: str | None = None,
    ) -> AdoptedFact | None:
        record = self.fact(kind, table, row_id, field=field)
        return self.adopted.get(record.id) if record is not None else None

    def value(
        self, kind: FactKind, table: str, row_id: int, *, field: str | None = None,
    ) -> Any:
        adopted = self.admission(kind, table, row_id, field=field)
        return adopted.value if adopted is not None else None

    def point(self, row: Record, reviewed_label_id: int | None) -> Record:
        point = row.copy()
        for kind, column, field in POINT_FIELDS:
            if reviewed_label_id is None:
                value = self.value(kind, "points", row["id"], field=column)
            elif kind == FactKind.TERMINAL_CAUSE:
                continue
            else:
                value = self.value(
                    kind, "point_outcome_gt_labels", reviewed_label_id,
                    field=f"evidence_json/sequence_binding/score/{field}",
                )
            point[column] = value if value is not None or kind != FactKind.TERMINAL_CAUSE else "unknown"
        return point

    def contact(self, event: Record) -> Record:
        kind = self.fact(FactKind.CONTACT_KIND, "ball_events", event["id"])
        if kind is None or kind.decision == Decision.NOT_APPLICABLE:
            return event
        accepted = self.adopted.get(kind.id)
        subtype = self.value(FactKind.CONTACT_SUBTYPE, "ball_events", event["id"])
        if accepted is not None:
            return {**event, "kind": accepted.value, "subtype": subtype, "status": "certain"}
        # Keep the candidate label for detection-only reference populations and
        # preserve timing and visibility when a certain contact becomes held.
        if event["status"] == "certain" and event["kind"] != "unknown":
            return {**event, "status": "probable"}
        return event

    def landing(self, row: Record) -> Record:
        if row["landing_source_kind"] != "observed" or row["landing_result"] not in (
            "in", "out_long", "out_wide", "out_both",
        ):
            return row
        value = self.value(FactKind.LANDING_RESULT, "shot_geometry_features", row["id"])
        return {**row, "landing_result": value or "uncertain"}

    def identity(self, row: Record) -> Record:
        value = self.value(FactKind.PLAYER_IDENTITY, "player_identity_maps", row["id"])
        return {
            **row, "global_player_id": value,
            "resolution_status": "resolved" if value is not None else "unresolved",
        }

    def pair(self, row: Record) -> Record:
        row_id = row["id"]
        team = self.admission(FactKind.SCORING_TEAM, "team_pair_assignments", row_id, field="scoring_team")
        return {
            **row,
            "pair_key": self.value(FactKind.COURT_PAIR, "team_pair_assignments", row_id),
            "scoring_team": team.value
            if team is not None and team.original.source.kind != SourceKind.REVIEWED_OPENING_SERVE
            else None,
        }

    def attribution(self, row: Record) -> Record:
        hitter_id = row["hitter_estimate_id"]
        identity_id = row["player_identity_map_id"]
        pair_id = row["team_pair_assignment_id"]
        result = row.copy()
        if hitter_id is not None and self.value(
            FactKind.SHOT_HITTER, "shot_hitter_estimates", hitter_id,
        ) != row["local_player_id"]:
            result.update(
                global_player_id=None, pair_key=None, scoring_team=None,
                identity_missing_reason="hitter_unresolved",
                pair_missing_reason="hitter_unresolved", scoring_team_missing_reason="hitter_unresolved",
            )
            return result
        if identity_id is not None:
            result["global_player_id"] = self.value(
                FactKind.PLAYER_IDENTITY, "player_identity_maps", identity_id,
            )
        if pair_id is not None:
            team = self.admission(
                FactKind.SCORING_TEAM, "team_pair_assignments", pair_id, field="scoring_team",
            )
            result["pair_key"] = self.value(FactKind.COURT_PAIR, "team_pair_assignments", pair_id)
            if team is None or team.original.source.kind != SourceKind.REVIEWED_OPENING_SERVE:
                result["scoring_team"] = team.value if team is not None else None
        return result

    def serve(self, row: Record) -> Record:
        gt = row["evidence_json"].get("outcome_gt")
        ordinary = "serve_attempts"
        gt_table = "point_outcome_gt_serve_attempts"
        uses_gt_number = gt is not None and gt["numbered"]
        number = self.value(
            FactKind.SERVE_NUMBER, gt_table if uses_gt_number else ordinary,
            gt["serve_attempt_id"] if uses_gt_number else row["id"],
        )
        result = self.value(
            FactKind.SERVE_RESULT, gt_table if gt is not None else ordinary,
            gt["serve_attempt_id"] if gt is not None else row["id"],
        )
        return {**row, "serve_number": number, "result": result or "unknown"}
