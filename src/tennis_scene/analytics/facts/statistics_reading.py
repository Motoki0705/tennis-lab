"""Look up the facts belonging to the rows selected for a statistics run."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.contracts import (
    Decision,
    FactKind,
    FactRecord,
    SourceKind,
)
from src.tennis_scene.analytics.facts.metric_evidence import PracticalSource
from src.tennis_scene.analytics.facts.outcomes import POINT_FIELDS
from src.tennis_scene.analytics.facts.policy import FactPolicy, GroupKey, group_key
from src.tennis_scene.analytics.facts.readings import (
    AdoptedFact,
    AdoptionBasis,
    FactReading,
)


def practical_sources(entry: AdoptedFact) -> tuple[PracticalSource, ...]:
    """Describe the admission and any geometry or winner source used by a metric."""
    row = entry.original
    candidate = row.prediction
    source = candidate.source if candidate is not None else row.source
    keys: list[PracticalSource] = []
    basis = entry.admission.adoption_basis
    if basis == AdoptionBasis.POLICY_RELAX:
        keys.append("policy_relax")
    elif basis == AdoptionBasis.ESTIMATE:
        keys.append("measured_estimate")
    elif basis == AdoptionBasis.UNVERIFIED_ESTIMATE:
        keys.append("unverified_estimate")
    if row.kind in (FactKind.LANDING_RESULT, FactKind.SHOT_OUTCOME, FactKind.SERVE_RESULT):
        if source.kind == SourceKind.GEOMETRY_OBSERVED:
            keys.append("observed_landing")
        elif source.kind == SourceKind.GEOMETRY_ESTIMATED:
            keys.append("estimated_landing")
        if source.field == "quality_json/line_call_nominal":
            keys.append("nominal_line_call")
    elif row.kind in (FactKind.CONTACT_ZONE, FactKind.LANDING_COURSE, FactKind.LANDING_DEPTH, FactKind.LANDING_LANE):
        if source.field in ("contact_y_m", "quality_json/landing_analysis_xyz_m"):
            keys.append("nearest_bin")
        elif source.kind == SourceKind.GEOMETRY_ESTIMATED:
            keys.append("estimated_landing")
    elif row.kind in (FactKind.POINT_WINNER, FactKind.POINT_WINNER_PAIR) and (
        source.kind == SourceKind.POINT_RULE
    ):
        keys.append("inferred_winner")
    elif row.kind in (FactKind.CONTACT_HEIGHT, FactKind.OUTGOING_SPEED) and source.kind == SourceKind.GEOMETRY_ESTIMATED:
        keys.append("estimated_measurement")
    return tuple(keys)


class StatisticsReading:
    def __init__(
        self, reading: FactReading, records: tuple[FactRecord, ...], *,
        practical: bool = False, policy: FactPolicy | None = None,
    ) -> None:
        self.practical = practical
        self.policy = policy
        self.by_id = {record.id: record for record in records}
        self.adopted = {entry.original.id: entry for entry in reading.records}
        self.records: dict[tuple[FactKind, str, int], list[FactRecord]] = defaultdict(list)
        self.points: dict[int, list[FactRecord]] = defaultdict(list)
        self.events: dict[int, list[FactRecord]] = defaultdict(list)
        for record in records:
            source = record.source
            self.records[record.kind, source.table, source.row_id].append(record)
            if record.subject.point_id is not None:
                self.points[record.subject.point_id].append(record)
            if record.subject.event_id is not None:
                self.events[record.subject.event_id].append(record)

    def cause_groups(self, records: Iterable[FactRecord]) -> set[tuple[GroupKey, str]]:
        result = set()
        for row in records:
            if row.prediction is None:
                continue
            key = group_key(row)
            if self.policy is None:
                decision = "policy_not_supplied"
            elif key not in self.policy.decisions:
                decision = "unknown_group"
            else:
                decision = self.policy.decisions[key] or "unmeasured"
            result.add((key, decision))
        return result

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
        facts = []
        for kind, column, field in POINT_FIELDS:
            if reviewed_label_id is None:
                entry = self.admission(kind, "points", row["id"], field=column)
            elif kind == FactKind.TERMINAL_CAUSE:
                continue
            else:
                entry = self.admission(
                    kind, "point_outcome_gt_labels", reviewed_label_id,
                    field=f"evidence_json/sequence_binding/score/{field}",
                )
            value = entry.value if entry is not None else None
            if entry is not None:
                facts.append(entry.original.id)
            point[column] = value if value is not None or kind != FactKind.TERMINAL_CAUSE else "unknown"
        if self.practical:
            point["ledger_fact_ids"] = tuple(facts)
            point["ledger_score_admitted"] = all(
                point[column] is not None for column in ("score_before_json", "score_after_json", "winner_team")
            )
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
        if self.practical:
            result = self.value(FactKind.LANDING_RESULT, "shot_geometry_features", row["id"])
            return {**row, "landing_result": result or "uncertain"}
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

    def shot_sources(self, event_ids: Iterable[int]) -> tuple[PracticalSource, ...]:
        kinds = {
            FactKind.CONTACT_KIND, FactKind.CONTACT_SUBTYPE, FactKind.SHOT_HITTER,
        }
        return self.sources(
            row for event_id in event_ids for row in self.events[event_id] if row.kind in kinds
        )

    def identity_sources(
        self, identity_ids: Iterable[int], pair_ids: Iterable[int],
    ) -> tuple[PracticalSource, ...]:
        return self.sources(
            row for kind, table, ids in (
                (FactKind.PLAYER_IDENTITY, "player_identity_maps", identity_ids),
                (FactKind.COURT_PAIR, "team_pair_assignments", pair_ids),
                (FactKind.SCORING_TEAM, "team_pair_assignments", pair_ids),
            ) for row_id in ids for row in self.records.get((kind, table, row_id), ())
        )

    def sources(self, rows: Iterable[FactRecord]) -> tuple[PracticalSource, ...]:
        return tuple(sorted({
            key for row in rows if (entry := self.adopted.get(row.id)) is not None
            for key in practical_sources(entry)
        }))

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
        bound = {**row, "serve_number": number, "result": result or "unknown"}
        if self.practical:
            facts = (
                self.fact(FactKind.SERVE_NUMBER, gt_table if uses_gt_number else ordinary,
                          gt["serve_attempt_id"] if uses_gt_number else row["id"]),
                self.fact(FactKind.SERVE_RESULT, gt_table if gt is not None else ordinary,
                          gt["serve_attempt_id"] if gt is not None else row["id"]),
            )
            bound["practical_sources"] = self.sources(fact for fact in facts if fact is not None)
            bound["practical_result_sources"] = self.sources((facts[1],)) if facts[1] is not None else ()
        return bound
