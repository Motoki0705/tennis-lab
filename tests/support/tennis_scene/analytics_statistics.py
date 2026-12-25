"""Build explicit statistics fixtures and S3 SHOT_ATTRIBUTION_FIELDS rows."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from src.tennis_scene.analytics.export import OUTCOME_GT_TABLES
from src.tennis_scene.analytics.facts.contracts import FactLedger, Scope
from src.tennis_scene.analytics.facts.policy import (
    FactPolicy,
    GroupKey,
    PolicyDecision,
    group_key,
)
from src.tennis_scene.analytics.facts.reader import project_facts
from src.tennis_scene.analytics.geometry import BIN_VERSION, DEFINITION_VERSION
from src.tennis_scene.analytics.hitter import DEFAULT_THRESHOLDS
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.outcome_gt.vocabulary import GT_SOURCE_KINDS
from src.tennis_scene.analytics.statistics import aggregate_statistics
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_cells import Cell
from src.tennis_scene.analytics.statistics_inputs import (
    StatisticsInput,
    practical_input,
    statistics_input,
)
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy
from src.utils.tennis_scoring import Side

FIXTURE_GT_SHA256 = "a" * 64
FIXTURE_GT_POLICY = OutcomeGtPolicy(FIXTURE_GT_SHA256, GT_SOURCE_KINDS, "high")


def shot_attribution_row(
    clip: Mapping[str, Any],
    event: Mapping[str, Any],
    match_point_key: str | None,
    **values: Any,
) -> dict[str, Any]:
    return {
        "owner_team_id": clip["owner_team_id"],
        "match_context_id": clip["match_context_id"],
        "clip_id": clip["id"],
        "dataset_clip_id": clip["clip_id"],
        "point_id": event["point_id"],
        "match_point_key": match_point_key,
        "ball_event_id": event["id"],
        "source_event_id": event["source_event_id"],
        "in_point": event["in_point"],
        "frame": event["frame"],
        "source_time_s": clip["global_start_sec"] + event["time_s"],
        "hitter_estimate_id": None,
        "hitter_rule_version": DEFAULT_THRESHOLDS.rule_version,
        "local_player_index": None,
        "local_player_id": None,
        "player_identity_map_id": None,
        "identity_scope": "fixture/match",
        "global_player_id": None,
        "team_pair_assignment_id": None,
        "pair_key": None,
        "court_side": None,
        "scoring_team": None,
        "identity_missing_reason": None,
        "pair_missing_reason": None,
        "scoring_team_missing_reason": None,
        **values,
    }


@dataclass
class MatchFixture:
    tables: dict[str, list[Row]] = field(
        default_factory=lambda: {
            "match_contexts": [
                {
                    "id": 1,
                    "sport_type": "soft_tennis",
                    "rules_json": {"type": "soft_tennis", "match_games": 3},
                }
            ],
            **{
                key: []
                for key in (
                    "clips",
                    "points",
                    "ball_events",
                    "serve_attempts",
                    "shot_geometry_features",
                    "shot_hitter_estimates",
                    "player_identity_maps",
                    "team_pair_assignments",
                    "shot_attributions",
                    *OUTCOME_GT_TABLES,
                )
            },
        }
    )
    outcome_gt: OutcomeGtPolicy | None = None

    def add(self, table: str, **values: Any) -> Row:
        row = {"id": len(self.tables[table]) + 1, **values}
        self.tables[table].append(row)
        return row

    def clip(
        self,
        *,
        start: float | None = None,
        status: str = "confirmed",
        gaps: tuple[tuple[int, int], ...] = (),
    ) -> Row:
        number = len(self.tables["clips"]) + 1
        start = float(number * 10) if start is None else start
        return self.add(
            "clips",
            clip_id=f"video/clip{number:02}",
            owner_team_id=1,
            match_context_id=1,
            global_start_sec=start,
            global_end_sec=start + 4,
            fps=30,
            num_frames=120,
            split="train",
            metadata_json={
                "human_annotation_score": {"status": status},
                "inactive_ball_intervals": [],
                "unlabelable_intervals": [{"start": lo, "end": hi} for lo, hi in gaps],
            },
        )

    def point(
        self,
        clip: Row,
        *,
        server: Side = "A",
        winner: Side = "A",
        cause: str = "unknown",
        cause_source: str = "manual_confirmed",
        assessment: str = "undetermined",
        key: str | None = None,
        **overrides: Any,
    ) -> Row:
        return self.add(
            "points",
            **{
                "clip_id": clip["id"],
                "match_context_id": 1,
                "match_point_key": key or f"point{len(self.tables['points']) + 1}",
                "start_frame": 0,
                "end_frame": 105,
                "completeness": "complete",
                "score_status": "confirmed",
                "winner_team": winner,
                "server_team": server,
                "terminal_cause": cause,
                "terminal_cause_source": cause_source
                if cause != "unknown"
                else "unknown",
                "error_assessment": assessment,
                "error_assessment_source": "manual_confirmed"
                if assessment != "undetermined"
                else None,
                "score_before_json": None,
                "score_after_json": None,
                "outcome_prediction_id": None,
                "evidence_json": {},
                **overrides,
            },
        )

    def event(
        self,
        point: Row,
        frame: int,
        subtype: str | None,
        side: int = 0,
        *,
        kind: str = "shot",
        **overrides: Any,
    ) -> Row:
        return self.add(
            "ball_events",
            **{
                "clip_id": point["clip_id"],
                "point_id": point["id"],
                "frame": frame,
                "time_s": frame / 30,
                "frame_uncertainty": 0,
                "subtype": subtype,
                "kind": kind,
                "court_side": side,
                "status": "certain",
                "adopted": True,
                "statistical_eligible": True,
                "in_point": True,
                "excluded_reason": None,
                "source_event_id": f"e{len(self.tables['ball_events']) + 1}",
                "provenance_json": {},
                **overrides,
            },
        )

    def attempt(
        self,
        point: Row,
        event: Row | None,
        number: int,
        result: str,
        *,
        replay: int = 0,
        fault: str | None = None,
        designated: str | None = None,
    ) -> Row:
        return self.add(
            "serve_attempts",
            clip_id=point["clip_id"],
            point_id=point["id"],
            ball_event_id=event["id"] if event else None,
            attempt_index=len(self.tables["serve_attempts"]),
            serve_number=number,
            result=result,
            source_kind="manual_confirmed",
            replay_index=replay,
            fault_cause=fault,
            evidence_json={"designated_receiver_global_id": designated},
        )

    def mappings(self, clip: Row, *, a_side: int = -1) -> None:
        for team, side, base in (("A", a_side, 10), ("B", -a_side, 20)):
            mapping_ids = []
            for i in (1, 2):
                mapping = self.add(
                    "player_identity_maps",
                    clip_id=clip["id"],
                    local_player_id=base + i,
                    global_player_id=f"{team}{i}",
                    start_frame=0,
                    end_frame=119,
                    resolution_status="resolved",
                    mapping_version="fixture",
                )
                mapping_ids.append(mapping["id"])
            self.add(
                "team_pair_assignments",
                clip_id=clip["id"],
                pair_key=f"pair-{team}",
                first_identity_map_id=mapping_ids[0],
                second_identity_map_id=mapping_ids[1],
                scoring_team=team,
                court_side=side,
                start_frame=0,
                end_frame=119,
                assignment_version="fixture",
                resolution_status="resolved",
            )

    def attribution(self, shot: Row, **values: Any) -> None:
        clip = self.tables["clips"][shot["clip_id"] - 1]
        point = self.tables["points"][shot["point_id"] - 1]
        self.tables["shot_attributions"].append(
            shot_attribution_row(clip, shot, point["match_point_key"], **values)
        )

    def attribute_to(self, shot: Row, team: Side) -> None:
        self.attribution(
            shot,
            scoring_team=team,
            pair_key=f"pair-{team}",
            global_player_id=f"{team}1",
        )

    def geometry(self, shot: Row, **overrides: Any) -> None:
        self.add(
            "shot_geometry_features",
            **{
                "ball_event_id": shot["id"],
                "definition_version": DEFINITION_VERSION,
                "bin_version": BIN_VERSION,
                "bins_json": {"contact_height": "1.0-1.5m"},
                "quality_json": {},
                "landing_source_kind": None,
                "landing_result": None,
                "landing_missing_reason": "tracking_gap",
                "line_margin_m": None,
                **overrides,
            },
        )

    def gt_release(self, *, sha256: str = FIXTURE_GT_SHA256) -> Row:
        return self.add(
            "point_outcome_gt_releases",
            owner_team_id=1,
            ingest_run_id=1,
            gt_schema="tennis_point_outcome_gt",
            gt_version=1,
            gt_sha256=sha256,
        )

    def gt_label(
        self,
        point: Row,
        cause: str,
        contact: Row | None = None,
        *,
        source: str = "ai_draft",
        confidence: str = "high",
        detail: str | None = None,
        terminal_frame: int | None = None,
        terminal_event: Row | None = None,
        release: Row | None = None,
    ) -> Row:
        """A GT label. A terminal event also sets the frame, as the GT file does."""
        release = release or self.tables["point_outcome_gt_releases"][-1]
        if terminal_event is not None and terminal_frame is None:
            terminal_frame = terminal_event["frame"]
        return self.add(
            "point_outcome_gt_labels",
            release_id=release["id"],
            clip_id=point["clip_id"],
            point_id=point["id"],
            match_point_key=point["match_point_key"],
            terminal_cause=cause,
            cause_detail=detail,
            deciding_contact_event_id=contact["id"] if contact else None,
            terminal_event_id=terminal_event["id"] if terminal_event else None,
            terminal_frame=terminal_frame,
            winner_team=point["winner_team"],
            confidence=confidence,
            label_source_kind=source,
            reviewer="fixture",
            rationale="fixture",
            evidence_json={},
        )

    def gt_attempt(
        self,
        label: Row,
        event: Row | None,
        number: int | None,
        result: str,
        *,
        replay: int | None = 0,
        fault: str | None = None,
        result_basis: str = "selected_visual_observation",
        result_reason: str | None = None,
    ) -> Row:
        index = sum(
            row["label_id"] == label["id"]
            for row in self.tables["point_outcome_gt_serve_attempts"]
        )
        return self.add(
            "point_outcome_gt_serve_attempts",
            label_id=label["id"],
            clip_id=label["clip_id"],
            ball_event_id=event["id"] if event else None,
            attempt_index=index,
            serve_number=number,
            replay_index=replay if number is not None else None,
            result=result,
            fault_cause=fault,
            result_basis=result_basis,
            result_evidence_json={"reason": result_reason} if result_reason else {},
        )

    def ledger(self, policy: InputPolicy) -> FactLedger:
        rows = {
            **self.tables,
            "ball_events": [{"event_source": "annotation", **row} for row in self.tables["ball_events"]],
            "points": [{"score_source": None, **row} for row in self.tables["points"]],
            "shot_geometry_features": [
                {"first_bounce_frame": None, "profile_id": None, **row}
                for row in self.tables["shot_geometry_features"]
            ],
            "player_identity_maps": [{"evidence_json": {}, **row} for row in self.tables["player_identity_maps"]],
            "team_pair_assignments": [{"evidence_json": {}, **row} for row in self.tables["team_pair_assignments"]],
            "point_outcome_gt_labels": [
                {"winner_consistency": "consistent", "undetermined_reason": None, **row}
                for row in self.tables["point_outcome_gt_labels"]
            ],
        }
        ledger: FactLedger = project_facts(
            rows, Scope(1, 1, 1), reviewed=False, statistics=statistics_input(self.tables, input_policy=policy),
        )
        return ledger

    def practical(
        self, input_policy: InputPolicy, *, groups: Mapping[GroupKey, PolicyDecision | None] | None = None,
    ) -> StatisticsInput:
        ledger = self.ledger(input_policy)
        policy = FactPolicy(
            "a" * 64, {}, {"ingest": ledger.input_configuration},
            groups if groups is not None else {group_key(row): None for row in ledger.records if row.prediction is not None},
        )
        return practical_input(self.tables, ledger, input_policy, policy)

    def aggregate(
        self, *, geometry_line_call_reference: bool = False, practical: bool = False,
    ) -> tuple[StatisticsInput, list[Cell]]:
        policy = InputPolicy.for_mode(
            "gt", outcome_gt=self.outcome_gt, geometry_line_call_reference=geometry_line_call_reference,
        )
        data: tuple[StatisticsInput, list[Cell]] = aggregate_statistics(
            self.tables, generation="fixture", input_policy=policy,
            practical=self.practical(policy) if practical else None,
        )
        return data
