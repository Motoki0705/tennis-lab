"""Hand-counted point, contact and score cases for the analytics populations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from src.tennis_scene.analytics.geometry import BIN_VERSION, DEFINITION_VERSION
from src.tennis_scene.analytics.hitter import DEFAULT_THRESHOLDS
from src.tennis_scene.analytics.metrics import METRIC_DEFINITIONS, MetricRecord
from src.tennis_scene.analytics.statistics import Cell, aggregate_statistics
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_inputs import (
    StatisticsInput,
    statistics_input,
)
from src.tennis_scene.clip_studio.project import count_to_dict
from src.utils.tennis_scoring import (
    ScoreCount,
    Side,
    SoftTennisRules,
    advance_point,
    server_at,
)
from tests.support.tennis_scene.analytics_statistics import shot_attribution_row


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
                )
            },
        }
    )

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
                "clip_studio_score": {"status": status},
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
                "adopted_in_v4": True,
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
                **overrides,
            },
        )

    def aggregate(self) -> tuple[StatisticsInput, list[Cell]]:
        data: tuple[StatisticsInput, list[Cell]] = aggregate_statistics(
            self.tables, generation="fixture"
        )
        return data


def _metric(
    cells: list[Cell],
    metric_id: str,
    subject_id: str,
    *,
    kind: str = "team",
    **filters: Any,
) -> MetricRecord:
    return next(
        cell.record
        for cell in cells
        if (cell.record.metric_id, cell.record.subject_type, cell.record.subject_id)
        == (metric_id, kind, subject_id)
        and {
            k: v
            for k, v in cell.record.filters.items()
            if k not in ("serve_number_evidence", "confirmation_evidence")
        }
        == {"generation": "fixture", **filters}
    )


@pytest.mark.parametrize(
    (
        "name",
        "cause",
        "winner",
        "sequence",
        "attempts",
        "rally",
        "return_result",
        "ace",
    ),
    [
        (
            "ace",
            "unreturned",
            "A",
            ["serve_overhead", "bounce"],
            [(0, 1, "in")],
            (1, 1),
            False,
            True,
        ),
        (
            "return_net",
            "net_error",
            "A",
            ["serve_overhead", "bounce", "groundstroke_backhand", "net_fault"],
            [(0, 1, "in")],
            (2, 1),
            False,
            False,
        ),
        (
            "return_out",
            "out_wide",
            "A",
            [
                "serve_overhead",
                "net_fault",
                "serve_underhand",
                "bounce",
                "groundstroke_backhand",
                "bounce",
            ],
            [(0, 1, "fault"), (2, 2, "in")],
            (2, 1),
            False,
            False,
        ),
        (
            "df",
            "double_fault",
            "B",
            ["serve_overhead", "net_fault", "serve_underhand", "net_fault"],
            [(0, 1, "fault"), (2, 2, "fault")],
            (0, 0),
            None,
            False,
        ),
        (
            "repeated_let",
            "unreturned",
            "A",
            [
                "serve_overhead",
                "service_let",
                "bounce",
                "serve_underhand",
                "service_let",
                "bounce",
                "serve_underhand",
                "bounce",
            ],
            [(0, 1, "let"), (3, 1, "let"), (6, 1, "in")],
            (1, 1),
            False,
            True,
        ),
        (
            "net_in_and_volley",
            "net_error",
            "B",
            [
                "serve_overhead",
                "bounce",
                "groundstroke_backhand",
                "net_in",
                "volley_center",
                "net_fault",
            ],
            [(0, 1, "in")],
            (3, 2),
            True,
            False,
        ),
    ],
)
def test_manual_boundary_outcomes(
    name: str,
    cause: str,
    winner: Side,
    sequence: list[str],
    attempts: list[tuple[int, int, str]],
    rally: tuple[int, int],
    return_result: bool | None,
    ace: bool,
) -> None:
    fixture = MatchFixture()
    clip = fixture.clip()
    fixture.mappings(clip)
    point = fixture.point(clip, cause=cause, winner=winner)
    events = []
    for position, subtype in enumerate(sequence):
        kind = {
            "bounce": "bounce",
            "net_in": "net",
            "net_fault": "net",
            "service_let": "net",
        }.get(subtype, "shot")
        side = 1 if subtype == "groundstroke_backhand" else -1
        replay_bounce = name == "repeated_let" and position in (2, 5)
        event = fixture.event(
            point,
            8 + 10 * position,
            subtype,
            side,
            kind=kind,
            point_id=None if replay_bounce else point["id"],
            in_point=not replay_bounce,
        )
        events.append(event)
        if kind == "shot":
            fixture.attribute_to(event, "B" if side == 1 else "A")
            fixture.geometry(event, landing_missing_reason="net_stopped")
    for replay, (pos, number, result) in enumerate(attempts):
        fixture.attempt(
            point,
            events[pos],
            number,
            result,
            replay=replay if name == "repeated_let" else 0,
            fault="net" if result == "fault" else None,
            designated="B2",
        )

    data, cells = fixture.aggregate()
    facts = data.local_points[point["id"]]
    assert facts.ace == ace
    assert facts.return_in_play is return_result
    assert len(facts.rally_contact_ids or ()) == rally[0]
    assert len(facts.rally_completed_ids or ()) == rally[1]
    assert (
        _metric(cells, "rally.contact_count", "1", kind="point").numerator == rally[0]
    )
    assert (
        _metric(cells, "rally.completed_shot_count", "1", kind="point").denominator == 1
    )
    assert (
        _metric(cells, "rally.completed_shot_count", "1", kind="point").numerator
        == rally[1]
    )
    first = _metric(cells, "serve.first_in_rate", "A")
    assert (first.numerator, first.denominator) == (
        int(name not in ("df", "return_out")),
        1,
    )
    receiver = _metric(cells, "return.in_play_rate", "B2", kind="player")
    if name == "net_in_and_volley":
        assert receiver.value is None
        assert receiver.excluded_by_reason["outcome_dependent_confirmation"] == 1
    else:
        assert (receiver.numerator, receiver.denominator) == (
            0,
            int(return_result is not None),
        )
    assert _metric(cells, "return.in_play_rate", "B1", kind="player").denominator == 0
    shots = {shot.id: shot.immediate for shot in facts.shots}
    errors = [shot_id for shot_id, result in shots.items() if result == cause]
    if name in ("return_net", "return_out", "net_in_and_volley"):
        assert errors == [events[-2]["id"]] == [facts.terminal_shot_id]
    if name in ("df", "return_out"):
        second = _metric(cells, "serve.second_point_win_rate", "A")
        assert (second.numerator, second.denominator) == (int(name == "return_out"), 1)
    if name == "df":
        assert facts.terminal_serve_attempt_id == 2
        assert shots == {events[0]["id"]: "fault", events[2]["id"]: "fault"}
        assert (
            _metric(
                cells, "point.terminal_cause_count", "A", terminal_cause="double_fault"
            ).numerator
            == 1
        )
        assert (
            _metric(
                cells, "point.terminal_cause_count", "A", terminal_cause="net_error"
            ).numerator
            == 0
        )
        assert _metric(cells, "return.point_win_rate", "B").value == 1
    if name == "repeated_let":
        assert [shot.id for shot in facts.shots if shot.excluded == "service_let"] == [
            events[0]["id"],
            events[3]["id"],
        ]
        assert _metric(cells, "shot.count", "A").numerator == 1
    if name == "ace":
        for metric_id in (
            "serve.point_win_rate",
            "serve.ace_count",
            "serve.ace_rate",
            "serve.first_point_win_rate",
            "shot.unreturned_point_count",
            "point.played_count",
        ):
            cell = _metric(cells, metric_id, "A")
            assert (cell.numerator, cell.denominator) == (1, 1)
        share = _metric(cells, "shot.type_share", "A", shot_subtype="serve_overhead")
        assert (share.numerator, share.denominator) == (1, 1)
    if name == "net_in_and_volley":
        assert shots[events[2]["id"]] == "legal"
        assert facts.unreturned_shot_id == events[2]["id"]


def test_scoped_s3_attribution_is_consumed_for_parts_of_a_point() -> None:
    fixture = MatchFixture()
    clip = fixture.clip()
    fixture.mappings(clip)
    point = fixture.point(clip, cause="unreturned")
    serve = fixture.event(point, 5, "serve_overhead", -1)
    # The old inference path would select A1 from these S2 and pair rows.
    fixture.add(
        "shot_hitter_estimates",
        ball_event_id=serve["id"],
        rule_version=DEFAULT_THRESHOLDS.rule_version,
        local_player_id=11,
        resolution_status="resolved",
    )
    fixture.attempt(point, serve, 1, "in")
    fixture.attribution(
        serve,
        scoring_team="A",
        pair_key="pair-A",
        global_player_id="A2",
        hitter_estimate_id=1,
        player_identity_map_id=2,
        team_pair_assignment_id=1,
    )
    _, cells = fixture.aggregate()
    assert _metric(cells, "serve.point_win_rate", "A2", kind="player").value == 1
    assert _metric(cells, "serve.point_win_rate", "A1", kind="player").denominator == 0


@pytest.mark.parametrize(
    ("subject_type", "subject_id", "export_values", "reason"),
    [
        (
            "player",
            "A1",
            {
                "identity_missing_reason": "identity_interval_missing_or_ambiguous",
                "pair_missing_reason": "global_identity_unresolved",
                "scoring_team_missing_reason": "court_pair_unresolved",
            },
            "identity_interval_missing_or_ambiguous",
        ),
        (
            "pair",
            "pair-A",
            {
                "global_player_id": "A1",
                "player_identity_map_id": 1,
                "pair_missing_reason": "court_pair_interval_missing_or_ambiguous",
                "scoring_team_missing_reason": "court_pair_unresolved",
            },
            "court_pair_interval_missing_or_ambiguous",
        ),
        (
            "team",
            "A",
            {
                "global_player_id": "A1",
                "player_identity_map_id": 1,
                "pair_key": "pair-A",
                "team_pair_assignment_id": 1,
                "scoring_team_missing_reason": "no_confirmed_scoring_anchor",
            },
            "no_confirmed_scoring_anchor",
        ),
        (
            "player",
            "A1",
            {
                "hitter_estimate_id": 1,
                "identity_missing_reason": "hitter_scene_lineage_mismatch",
                "pair_missing_reason": "global_identity_unresolved",
                "scoring_team_missing_reason": "court_pair_unresolved",
            },
            "hitter_scene_lineage_mismatch",
        ),
        ("team", "A", None, "s3_shot_attribution_missing"),
    ],
)
def test_s3_shot_holds_remain_unknown_despite_confirmed_server(
    subject_type: str,
    subject_id: str,
    export_values: dict[str, Any] | None,
    reason: str,
) -> None:
    fixture = MatchFixture()
    clip = fixture.clip()
    fixture.mappings(clip)
    point = fixture.point(clip, cause="unreturned")
    serve = fixture.event(point, 10, "serve_underhand", -1)
    fixture.attempt(point, serve, 1, "in")
    if export_values is not None:
        fixture.attribution(serve, **export_values)

    data, cells = fixture.aggregate()
    candidate = next(
        cell
        for cell in cells
        if cell.record.metric_id == "shot.count"
        and (cell.record.subject_type, cell.record.subject_id)
        == (subject_type, subject_id)
    )
    assert candidate.unknown_by_reason == {reason: 1}
    assert candidate.record.denominator == 0
    assert candidate.record.status == "unavailable"
    assert _metric(cells, "serve.point_win_rate", "A").value == 1
    assert data.contacts[0].views[0].attribution.team is None


@pytest.mark.parametrize("table", ["player_identity_maps", "team_pair_assignments"])
def test_s3_persisted_rows_require_the_scoped_attribution_export(table: str) -> None:
    fixture = MatchFixture()
    fixture.mappings(fixture.clip())
    for other in {"player_identity_maps", "team_pair_assignments"} - {table}:
        fixture.tables[other] = []
    del fixture.tables["shot_attributions"]
    with pytest.raises(ValueError, match="require S3 shot_attributions"):
        fixture.aggregate()


def test_contact_conditions_and_score_deduplicate_at_different_units() -> None:
    fixture = MatchFixture()
    for start, a_side, key in (
        (10.0, -1, "duplicated"),
        (10.0, -1, "duplicated"),
        (22.0, 1, "later"),
    ):
        clip = fixture.clip(start=start)
        fixture.mappings(clip, a_side=a_side)
        point = fixture.point(clip, key=key, cause="net_error", winner="B")
        serve = fixture.event(point, 4, "serve_overhead", a_side)
        fixture.attribute_to(serve, "A")
        fixture.attempt(point, serve, 1, "in", designated="B1")
        for index in range(6):
            side = -a_side if index % 2 == 0 else a_side
            shot = fixture.event(point, 14 + index * 10, "groundstroke_backhand", side)
            fixture.attribute_to(shot, "A" if side == a_side else "B")
            if key == "duplicated" and side == a_side:
                fixture.geometry(
                    shot,
                    landing_missing_reason="net_stopped"
                    if index == 5
                    else "intercepted_before_bounce",
                )
        fixture.event(point, 74, "net_fault", kind="net")
    data, cells = fixture.aggregate()

    assert set(METRIC_DEFINITIONS) == {cell.record.metric_id for cell in cells}
    assert len(data.points) == 2 and len(data.contacts) == 14
    assert data.points[0].id == 1
    a_id = {"kind": "pair"}
    total = _metric(cells, "point.win_rate", "pair-A", **a_id)
    assert (total.numerator, total.denominator) == (0, 2)
    assert total.source_ids["denominator_point_ids"] == [1, 3]
    bins = {"contact_height": "1.0-1.5m"}
    conditional = _metric(cells, "conditional.point_win_rate", "A", bins=bins)
    assert (conditional.numerator, conditional.denominator) == (0, 1)
    assert conditional.source_ids["denominator_support_ball_event_ids"] == [3, 5, 7]
    errors = _metric(
        cells, "conditional.shot_error_rate", "A", bins=bins, shot_role="non_serve"
    )
    assert (errors.numerator, errors.denominator, errors.unknown_count) == (1, 1, 3)
    assert errors.excluded_by_reason["outcome_dependent_confirmation"] == 2
    assert errors.source_ids["numerator_ball_event_ids"] == [7]
    player = _metric(cells, "shot.terminal_error_rate", "A1", kind="player")
    assert (player.numerator, player.denominator) == (2, 2)
    coverage = _metric(
        cells, "conditional.landing_out_rate", "A", bins={"landing_lane": "left"}
    )
    assert coverage.value is None and coverage.status == "unavailable"
    assert coverage.excluded_by_reason["intercepted_before_bounce"] == 2
    assert coverage.excluded_by_reason["net_stopped"] == 1


def test_geometry_conflict_and_observed_only_landing_population() -> None:
    fixture = MatchFixture()
    clip = fixture.clip()
    fixture.mappings(clip)
    point = fixture.point(clip, cause="out_long", assessment="forced", winner="A")
    serve = fixture.event(point, 9, "serve_overhead", -1)
    fixture.attempt(point, serve, 1, "in")
    target = fixture.event(point, 22, "volley_forehand", 1)
    fixture.attribute_to(serve, "A")
    fixture.attribute_to(target, "B")
    fixture.event(point, 35, "bounce", kind="bounce")
    detail = {
        "bins_json": {
            "contact_height": "1.0-1.5m",
            "landing_lane": "right",
            "landing_depth": "0-2m",
        },
        "landing_missing_reason": None,
        "landing_result": "in",
    }
    fixture.geometry(serve, **detail, landing_source_kind="estimated")
    fixture.geometry(target, **detail, landing_source_kind="observed")
    data, cells = fixture.aggregate()
    assert data.local_points[1].diagnostics == (
        {
            "reason": "geometry_outcome_conflict",
            "ball_event_id": target["id"],
            "shot_geometry_id": 2,
            "linked_outcome": "out_long",
            "geometry_call": "in",
        },
    )
    assert data.local_points[1].cause == "out_long"
    rate = _metric(
        cells, "conditional.landing_out_rate", "B", bins={"landing_depth": "0-2m"}
    )
    assert (rate.value, rate.denominator) == (1, 1)
    assert rate.excluded_by_reason == {"estimated_landing": 1}
    assert (
        _metric(
            cells,
            "conditional.landing_point_win_rate",
            "B",
            bins={"landing_lane": "right"},
        ).value
        == 0
    )
    assert _metric(cells, "point.forced_error_count", "B").value == 1
    assert _metric(cells, "point.unforced_error_count", "B").value == 0


def _return_contact(
    fixture: MatchFixture, point: Row, *, serve_team: Side = "B"
) -> tuple[Row, Row]:
    side = 1 if serve_team == "B" else -1
    serve = fixture.event(point, 8, "serve_overhead", side)
    fixture.attribute_to(serve, serve_team)
    attempt = fixture.attempt(point, serve, 1, "in")
    returned = fixture.event(point, 25, "groundstroke_forehand", -side)
    fixture.attribute_to(returned, "A" if serve_team == "B" else "B")
    return returned, attempt


def test_landing_rate_requires_adjudication_independent_of_receiver_contact() -> None:
    fixture = MatchFixture()
    continued_ids = []
    for _ in range(2):
        point = fixture.point(fixture.clip(), server="B", winner="B")
        returned, _ = _return_contact(fixture, point)
        next_shot = fixture.event(point, 65, "volley_forehand", 1)
        fixture.attribute_to(next_shot, "B")
        fixture.geometry(
            returned,
            bins_json={"landing_lane": "left"},
            landing_source_kind="observed",
            landing_result="in",
            landing_missing_reason=None,
        )
        continued_ids.append(returned["id"])
    point = fixture.point(fixture.clip(), server="B", winner="B")
    unreviewed, _ = _return_contact(fixture, point)
    fixture.geometry(
        unreviewed,
        bins_json={"landing_lane": "left"},
        landing_source_kind="observed",
        landing_result="in",
        landing_missing_reason=None,
    )

    metric = "conditional.landing_out_rate"
    bins = {"landing_lane": "left"}
    _, cells = fixture.aggregate()
    rate = _metric(cells, metric, "A", bins=bins)
    assert (rate.value, rate.denominator, rate.unknown_count, rate.status) == (
        None,
        0,
        1,
        "unavailable",
    )
    assert (rate.estimate_kind, rate.lower_bound, rate.upper_bound) == ("bounds", 0, 1)
    assert rate.excluded_by_reason["outcome_dependent_confirmation"] == 2
    assert rate.source_ids["excluded_ball_event_ids"] == continued_ids
    coverage = rate.filters["confirmation_evidence"]
    assert coverage["by_route"]["continued_play"]["excluded_by_reason"] == {
        "outcome_dependent_confirmation": 2
    }

    point.update(terminal_cause="out_long", terminal_cause_source="manual_confirmed")
    _, cells = fixture.aggregate()
    rate = _metric(cells, metric, "A", bins=bins)
    assert (rate.numerator, rate.denominator, rate.value) == (1, 1, None)
    assert rate.estimate_kind == "bounds"
    assert rate.lower_bound == pytest.approx(1 / 3)
    assert rate.upper_bound == 1.0
    assert rate.source_ids["denominator_ball_event_ids"] == [unreviewed["id"]]


def test_nonserve_error_rates_exclude_continuation_and_annotation_only_net() -> None:
    fixture = MatchFixture()
    continued = fixture.point(fixture.clip(), server="B", winner="B")
    legal, _ = _return_contact(fixture, continued)
    following = fixture.event(continued, 65, "volley_forehand", 1)
    fixture.attribute_to(following, "B")
    point = fixture.point(
        fixture.clip(),
        server="B",
        winner="B",
        cause="net_error",
        cause_source="derived_v4_score",
    )
    net, _ = _return_contact(fixture, point)
    stop = fixture.event(point, 45, "net_fault", kind="net")
    for event in (legal, net):
        fixture.geometry(event)
    _, cells = fixture.aggregate()
    cases: tuple[tuple[str, dict[str, Any]], ...] = (
        ("shot.terminal_error_rate", {}),
        (
            "conditional.shot_error_rate",
            {"bins": {"contact_height": "1.0-1.5m"}, "shot_role": "return"},
        ),
    )
    for metric, filters in cases:
        rate = _metric(cells, metric, "A", **filters)
        assert (rate.value, rate.denominator, rate.unknown_count) == (None, 0, 0)
        assert rate.excluded_by_reason["outcome_dependent_confirmation"] == 2
        assert rate.source_ids["excluded_ball_event_ids"] == [legal["id"], net["id"]]
        assert stop["id"] in rate.source_ids["excluded_support_ball_event_ids"]


def test_terminal_cause_counts_exclude_annotation_only_net() -> None:
    fixture = MatchFixture()
    net = fixture.point(
        fixture.clip(), winner="B", cause="net_error", cause_source="derived_v4_score"
    )
    out = fixture.point(fixture.clip(), winner="B")
    for point in (net, out):
        shot = fixture.event(point, 37, "groundstroke_forehand", -1)
        fixture.attribute_to(shot, "A")
    fixture.event(net, 47, "net_fault", kind="net")
    fixture.event(out, 51, "bounce", kind="bounce")
    metric = "point.terminal_cause_count"
    _, cells = fixture.aggregate()
    rate = _metric(cells, metric, "A", terminal_cause="net_error")
    assert (rate.value, rate.denominator, rate.unknown_count) == (None, 0, 1)
    assert rate.source_ids["excluded_point_ids"] == [net["id"]]
    assert rate.excluded_by_reason["outcome_dependent_confirmation"] == 1
    df = _metric(cells, "serve.double_fault_rate", "A")
    assert df.value is None
    assert (
        df.filters["confirmation_evidence"]["excluded_units"][str(net["id"])]["route"]
        == "annotated_net_stop"
    )

    out.update(terminal_cause="out_long", terminal_cause_source="manual_confirmed")
    _, cells = fixture.aggregate()
    rate = _metric(cells, metric, "A", terminal_cause="net_error")
    assert (rate.numerator, rate.denominator, rate.value) == (0, 1, 0.0)
    assert rate.source_ids["denominator_point_ids"] == [out["id"]]
    df = _metric(cells, "serve.double_fault_rate", "A")
    assert (df.numerator, df.denominator) == (0, 1)


def test_service_rates_distinguish_return_established_serve_from_reviewed_result() -> (
    None
):
    fixture = MatchFixture()
    for source in ("derived_v4_score", "manual_confirmed"):
        point = fixture.point(
            fixture.clip(),
            cause="out_long",
            winner="A",
        )
        _, attempt = _return_contact(fixture, point, serve_team="A")
        attempt["source_kind"] = source
        if source == "derived_v4_score":
            attempt["evidence_json"].update(
                number_reason="confirmed_start_and_transitions",
                result_reason="certain_in_point_return",
            )
    point = fixture.point(fixture.clip(), cause="unreturned")
    ace = fixture.event(point, 8, "serve_overhead", -1)
    fixture.attribute_to(ace, "A")
    fixture.attempt(point, ace, 1, "in")
    _, cells = fixture.aggregate()
    for metric, actor, expected in (
        ("serve.first_in_rate", "A", (2, 2)),
        ("serve.ace_rate", "A", (1, 2)),
        ("return.in_play_rate", "B", (0, 2)),
    ):
        record = _metric(cells, metric, actor)
        assert (record.numerator, record.denominator) == expected
        assert record.excluded_by_reason["outcome_dependent_confirmation"] == 1


def test_first_serve_denominator_requires_numbering_independent_of_its_result() -> None:
    fixture = MatchFixture()
    for winner in ("A", "B"):
        point = fixture.point(fixture.clip(), winner=winner, start_frame=None)
        serve = fixture.event(point, 8, "serve_overhead", -1)
        fixture.attempt(point, serve, 1, "in").update(
            serve_number=None,
            source_kind="derived_v4_score",
            evidence_json={"number_reason": "initial_or_transition_unconfirmed"},
        )
    point = fixture.point(fixture.clip(), start_frame=None)
    fault = fixture.event(point, 8, "serve_overhead", -1)
    second = fixture.event(point, 28, "serve_overhead", -1)
    for event, number, result in ((fault, 1, "fault"), (second, 2, "in")):
        fixture.attribute_to(event, "A")
        fixture.geometry(event)
        fixture.attempt(point, event, number, result).update(
            source_kind="derived_v4_score",
            evidence_json={"number_reason": "observed_fault_transition"},
        )
    _, cells = fixture.aggregate()
    first = _metric(cells, "serve.first_in_rate", "A")
    assert (first.value, first.denominator, first.unknown_count) == (None, 0, 2)
    assert first.excluded_by_reason == {"serve_number_depends_on_own_result": 1}
    assert first.filters["confirmation_evidence"]["by_numbering_basis"][
        "observed_fault_transition"
    ] == {
        "candidates": 1,
        "adopted": 0,
        "excluded_by_reason": {"serve_number_depends_on_own_result": 1},
        "unknown_by_reason": {},
    }
    rate = _metric(cells, "serve.second_point_win_rate", "A")
    assert (rate.numerator, rate.denominator) == (1, 1)
    shot_rate = _metric(
        cells,
        "conditional.shot_error_rate",
        "A",
        shot_role="serve",
        bins={"contact_height": "1.0-1.5m"},
    )
    assert (shot_rate.value, shot_rate.denominator) == (None, 0)
    assert shot_rate.excluded_by_reason["outcome_dependent_confirmation"] == 1

    point = fixture.point(fixture.clip())
    serve = fixture.event(point, 8, "serve_overhead", -1)
    fixture.attempt(point, serve, 1, "in")
    _, cells = fixture.aggregate()
    first = _metric(cells, "serve.first_in_rate", "A")
    assert (first.numerator, first.denominator, first.status) == (1, 1, "partial")
    assert (
        first.filters["confirmation_evidence"]["by_numbering_basis"][
            "manual_confirmed"
        ]["adopted"]
        == 1
    )


@pytest.mark.parametrize("attempt_view", [0, 1], ids=["cut_clip", "full_clip"])
def test_return_and_rally_use_all_persisted_serve_observations(
    attempt_view: int,
) -> None:
    fixture = MatchFixture()
    points = [
        fixture.point(
            fixture.clip(start=10.0),
            key="same",
            completeness="truncated_end",
            end_frame=None,
        ),
        fixture.point(
            fixture.clip(start=10.0), key="same", cause="net_error", end_frame=36
        ),
    ]
    serves = [fixture.event(point, 5, "serve_overhead", -1) for point in points]
    returned = fixture.event(points[1], 26, "groundstroke_forehand", 1)
    fixture.event(points[1], 33, "net_fault", kind="net")
    for serve in serves:
        fixture.attribute_to(serve, "A")
    fixture.attribute_to(returned, "B")
    attempt = fixture.attempt(points[attempt_view], serves[attempt_view], 1, "in")
    attempt["evidence_json"]["overlapping_observations"] = [
        {
            "clip_id": point["clip_id"],
            "point_id": point["id"],
            "ball_event_id": serve["id"],
            "result": "in",
        }
        for point, serve in zip(points, serves, strict=True)
    ]
    data, cells = fixture.aggregate()
    rate = _metric(cells, "return.in_play_rate", "B")
    assert (rate.numerator, rate.denominator) == (0, 1)
    assert rate.source_ids["denominator_serve_attempt_ids"] == [attempt["id"]]
    assert data.points[0].serve_attempt_ids == (attempt["id"],)
    assert data.points[0].rally_contact_ids == (serves[0]["id"], returned["id"])
    assert data.points[0].rally_completed_ids == (serves[0]["id"],)


def test_context_held_serve_is_an_unknown_contact() -> None:
    fixture = MatchFixture()
    point = fixture.point(fixture.clip())
    first = fixture.event(point, 5, "serve_overhead", -1)
    second = fixture.event(point, 30, "serve_overhead", -1)
    for serve in (first, second):
        fixture.attribute_to(serve, "A")
    attempt = fixture.attempt(point, second, 2, "unknown")
    attempt.update(serve_number=None, source_kind="derived_v4_score")
    attempt["evidence_json"]["point_context_reason"] = "serve_after_live_play"
    _, cells = fixture.aggregate()
    record = _metric(cells, "shot.count", "A")
    assert (record.numerator, record.denominator, record.unknown_count) == (1, 1, 1)
    assert record.source_ids["denominator_ball_event_ids"] == [first["id"]]
    cell = next(cell for cell in cells if cell.record is record)
    assert cell.unknown_by_reason == {"serve_after_live_play": 1}


@pytest.mark.parametrize("manual_cause", ["unknown", "other"])
def test_reviewed_double_fault_supplies_one_terminal_cause(manual_cause: str) -> None:
    fixture = MatchFixture()
    point = fixture.point(fixture.clip(), winner="B", cause=manual_cause)
    for number, frame in ((1, 7), (2, 28)):
        fault = fixture.event(point, frame, "serve_overhead", -1)
        fixture.attempt(point, fault, number, "fault", fault="net_fault")
        fixture.event(point, frame + 4, "net_fault", kind="net")
    data, cells = fixture.aggregate()
    cause = _metric(
        cells, "point.terminal_cause_count", "A", terminal_cause="double_fault"
    )
    double_fault = _metric(cells, "serve.double_fault_count", "A")
    if manual_cause == "unknown":
        assert data.points[0].local[0].cause == "double_fault"
        assert (cause.value, cause.denominator) == (None, 0)
        assert (double_fault.numerator, double_fault.denominator) == (1, 1)
        df_rate = _metric(cells, "serve.double_fault_rate", "A")
        assert (df_rate.numerator, df_rate.denominator) == (1, 1)
        assert cause.source_ids["excluded_support_serve_attempt_ids"] == [1, 2]
        assert cause.source_ids["excluded_point_ids"] == [point["id"]]
        assert (
            cause.filters["confirmation_evidence"]["excluded_units"][str(point["id"])][
                "route"
            ]
            == "reviewed_double_fault_from_attempts"
        )
    else:
        assert (cause.numerator, cause.denominator) == (0, 1)
        assert data.points[0].local[0].cause == "other"
        assert (
            data.points[0].local[0].diagnostics[-1]["reason"]
            == "manual_terminal_cause_conflicts_with_double_fault"
        )


@pytest.mark.parametrize(
    "metric_id,bins",
    [
        ("conditional.point_win_rate", {"contact_height": "1.0-1.5m"}),
        ("conditional.landing_point_win_rate", {"landing_lane": "right"}),
    ],
)
def test_conditional_points_keep_unobservable_points(
    metric_id: str, bins: dict[str, str]
) -> None:
    fixture = MatchFixture()
    covered = fixture.point(fixture.clip())
    shot = fixture.event(covered, 18, "volley_forehand", -1)
    fixture.attribute_to(shot, "A")
    fixture.geometry(shot, bins_json=bins, landing_source_kind="observed")
    fixture.point(fixture.clip(gaps=((0, 105),)), winner="B")
    outside = fixture.point(fixture.clip(), winner="B")
    other = fixture.event(outside, 18, "volley_forehand", -1)
    fixture.attribute_to(other, "A")
    fixture.geometry(
        other,
        bins_json={"contact_height": "0.5-1.0m", "landing_lane": "left"},
        landing_source_kind="observed",
    )
    landing = metric_id == "conditional.landing_point_win_rate"
    if landing:
        for reason in ("net_stopped", "tracking_gap"):
            point = fixture.point(fixture.clip(), winner="B")
            attempt = fixture.event(point, 18, "volley_forehand", -1)
            fixture.attribute_to(attempt, "A")
            fixture.geometry(attempt, bins_json={}, landing_missing_reason=reason)
    _, cells = fixture.aggregate()
    cell = next(
        cell
        for cell in cells
        if cell.record is _metric(cells, metric_id, "A", bins=bins)
    )
    record = cell.record
    assert (
        record.numerator,
        record.denominator,
        record.unknown_count,
        record.status,
    ) == (1, 1, 2 if landing else 1, "partial")
    assert record.excluded_by_reason == (
        {"other_bin": 1, "net_stopped": 1} if landing else {"other_bin": 1}
    )
    assert cell.unknown_by_reason == (
        {"point_contact_coverage_gap": 1, "tracking_gap": 1}
        if landing
        else {"point_contact_coverage_gap": 1}
    )


def test_coverage_gap_truncation_and_unconfirmed_scores_hold_only_affected_populations() -> (
    None
):
    fixture = MatchFixture()
    clip = fixture.clip(gaps=((14, 32),))
    point = fixture.point(clip, cause="unreturned")
    serve = fixture.event(point, 5, "serve_overhead", -1)
    fixture.attempt(point, serve, 1, "in")
    fixture.event(point, 19, "bounce", kind="bounce")
    clip2 = fixture.clip()
    early = fixture.point(
        clip2, completeness="truncated_start", end_frame=None, cause="unreturned"
    )
    fixture.event(early, 22, "volley_center", -1)
    clip3 = fixture.clip()
    late = fixture.point(clip3, completeness="truncated_end", cause="unreturned")
    late_serve = fixture.event(late, 9, "serve_underhand", -1)
    fixture.attempt(late, late_serve, 2, "in")
    fixture.clip(status="multiple_points")
    careless = fixture.point(
        fixture.clip(status="auto"), score_status="auto", cause="unreturned"
    )
    fixture.event(careless, 10, "serve_overhead", -1)

    data, cells = fixture.aggregate()
    assert data.local_points[1].ace is None
    assert data.local_points[1].terminal_reason == "terminal_contact_coverage_gap"
    assert data.local_points[2].terminal_reason == "point_end_unresolved"
    assert data.local_points[3].terminal_reason == "point_truncated"
    assert data.local_points[4].winner is None and data.local_points[4].cause is None
    rate = _metric(cells, "point.win_rate", "A")
    assert (rate.numerator, rate.denominator, rate.unknown_count, rate.status) == (
        3,
        3,
        2,
        "partial",
    )
    assert _metric(cells, "serve.ace_count", "A").status == "unavailable"
    assert all(point.rally_contact_ids is None for point in data.points)
    assert _metric(cells, "point.unforced_error_count", "B").value is None


def test_confirmed_v4_terminal_event_can_close_the_rally_before_the_clip_tail() -> None:
    fixture = MatchFixture()
    clip = fixture.clip(gaps=((70, 88),))
    point = fixture.point(
        clip,
        end_frame=None,
        completeness="unknown",
        cause="net_error",
        cause_source="derived_v4_score",
    )
    serve = fixture.event(point, 7, "serve_overhead", -1)
    fixture.attempt(point, serve, 1, "in")
    returned = fixture.event(point, 22, "groundstroke_backhand", 1)
    net = fixture.event(point, 35, "net_fault", kind="net")
    for frame, kind in ((42, "bounce"), (58, "shot")):
        fixture.event(
            point,
            frame,
            None,
            kind=kind,
            point_id=None,
            adopted_in_v4=False,
            in_point=False,
            status=None,
            excluded_reason="after_terminal_net",
        )
    clip["metadata_json"]["terminal_v4_evidence"] = {
        "cause": "net_error",
        "clip_id": clip["clip_id"],
        "source_event_ids": [
            event["source_event_id"] for event in (serve, returned, net)
        ],
    }
    facts = statistics_input(fixture.tables).local_points[1]
    assert facts.terminal_shot_id == returned["id"]
    assert facts.rally_contact_ids == (serve["id"], returned["id"])
    assert facts.rally_completed_ids == (serve["id"],)


def _score_ledger(
    fixture: MatchFixture, score: ScoreCount, winners: list[Side]
) -> None:
    rules = SoftTennisRules(3)
    for winner in winners:
        after = advance_point(rules, score, winner)
        fixture.point(
            fixture.clip(),
            winner=winner,
            server=server_at(rules, score, "A"),
            score_before_json=count_to_dict(score),
            score_after_json=count_to_dict(after),
        )
        score = after


def test_score_populations_count_repeated_break_points_and_hold_incomplete_games() -> (
    None
):
    fixture = MatchFixture()
    _score_ledger(
        fixture, ScoreCount(), ["A", "A", "B", "B", "B", "A", "B", "A", "B", "B"]
    )
    _score_ledger(fixture, ScoreCount(games=(0, 1), points=(1, 3)), ["B"])
    _, cells = fixture.aggregate()
    converted = _metric(cells, "score.break_point_conversion_rate", "B")
    saved = _metric(cells, "score.break_point_saved_rate", "A")
    assert (converted.numerator, converted.denominator) == (1, 3)
    assert (saved.numerator, saved.denominator) == (2, 3)
    assert converted.source_ids["denominator_point_ids"] == [6, 8, 10]
    assert _metric(
        cells, "score.game_point_conversion_rate", "B"
    ).value == pytest.approx(1 / 3)
    regular = _metric(cells, "game.return_win_rate", "B")
    assert (regular.numerator, regular.denominator, regular.unknown_count) == (1, 1, 1)
    assert regular.source_ids["denominator_game_ids"] == [10]
    assert regular.source_ids["denominator_support_point_ids"] == list(range(1, 11))
    assert _metric(cells, "game.service_win_rate", "A").value == 0
    assert _metric(cells, "score.match_point_conversion_rate", "B").value is None


def test_final_game_is_a_match_point_population_without_a_regular_game() -> None:
    fixture = MatchFixture()
    _score_ledger(fixture, ScoreCount(games=(1, 1)), ["B"] * 7)
    _, cells = fixture.aggregate()
    assert _metric(cells, "game.service_win_rate", "B").excluded_by_reason == {
        "final_game_or_tiebreak": 1
    }
    assert _metric(cells, "score.break_point_conversion_rate", "A").denominator == 0
    last = _metric(cells, "score.match_point_conversion_rate", "B")
    assert last.source_ids["numerator_point_ids"] == [7]
    assert last.value == 1


def _cell(cells: list[Cell], metric_id: str, subject_id: str, **filters: Any) -> Cell:
    record = _metric(cells, metric_id, subject_id, **filters)
    return next(cell for cell in cells if cell.record is record)


def _routes(record: MetricRecord) -> set[str]:
    return set(record.filters["confirmation_evidence"]["by_route"])


def _inferred_point(
    fixture: MatchFixture,
    *,
    cause: str,
    winner: Side | None,
    contacts: list[tuple[str, Side | None]],
    attempts: list[tuple[int, int, str, str]],
    deciding: int | None,
) -> Row:
    """Store one state-machine point with probable detected contacts."""
    clip = fixture.clip()
    fixture.mappings(clip)
    point = fixture.point(
        clip,
        server="A",
        winner=winner,  # type: ignore[arg-type]
        cause=cause,
        cause_source="point_rule",
        score_status="unknown",
        outcome_prediction_id=1,
    )
    events = []
    for index, (kind, team) in enumerate(contacts):
        event = fixture.event(
            point,
            10 + 12 * index,
            None,
            kind=kind,
            status="probable",
            adopted_in_v4=None,
            statistical_eligible=True,
            event_source="rule",
        )
        if team is not None:
            fixture.attribute_to(event, team)
        events.append(event)
    for position, number, result, reason in attempts:
        row = fixture.attempt(point, events[position], number, result)
        row.update(source_kind="point_rule", evidence_json={"number_reason": reason})
    point["evidence_json"] = {
        "deciding_contact_ball_event_id": events[deciding]["id"]
        if deciding is not None
        else None
    }
    return point


_FIRST = "rule_first_serve_after_oracle_clip"


def test_inferred_ace_supplies_winner_cause_and_serves_without_a_score() -> None:
    fixture = MatchFixture()
    _inferred_point(
        fixture,
        cause="unreturned",
        winner="A",
        contacts=[("shot", "A"), ("bounce", None), ("bounce", None)],
        attempts=[(0, 1, "in", _FIRST)],
        deciding=0,
    )
    _, cells = fixture.aggregate()
    for metric_id, subject, value, route in (
        ("point.played_count", "A", 1, "point_rule_segment"),
        ("point.win_rate", "A", 1, "point_rule_winner"),
        ("return.point_win_rate", "B", 0, "point_rule_winner"),
        ("serve.first_in_rate", "A", 1, "point_rule_serve_outcome"),
        ("serve.ace_rate", "A", 1, "point_rule_terminal_cause"),
        ("serve.double_fault_rate", "A", 0, "point_rule_terminal_cause"),
    ):
        record = _metric(cells, metric_id, subject)
        assert (record.value, record.estimate_kind) == (value, "exact"), metric_id
        assert _routes(record) == {route}, metric_id
    assert _metric(
        cells, "point.terminal_cause_count", "B", terminal_cause="unreturned"
    ).value == 1
    # An unreturned serve establishes a failed return but no return in play.
    returned = _metric(cells, "return.in_play_rate", "B")
    assert (returned.lower_bound, returned.upper_bound) == (0, 1)
    for metric_id, subject in (
        ("score.break_point_conversion_rate", "B"),
        ("game.service_win_rate", "A"),
    ):
        cell = _cell(cells, metric_id, subject)
        assert cell.record.value is None
        assert cell.unknown_by_reason == {"score_reconstruction_unavailable": 1}
    error = _cell(cells, "point.forced_error_count", "B")
    assert error.unknown_by_reason == {"error_assessment_undetermined": 1}
    assert _cell(cells, "shot.terminal_error_rate", "A").record.value is None


@pytest.mark.parametrize(
    ("cause", "winner", "contacts", "attempts", "deciding", "expected"),
    [
        (
            "double_fault",
            "B",
            [("shot", "A"), ("net", None), ("shot", "A"), ("bounce", None)],
            [(0, 1, "fault", _FIRST), (2, 2, "fault", "rule_fault_transition")],
            2,
            {"serve.double_fault_rate": 1, "serve.ace_rate": 0, "serve.first_in_rate": 0},
        ),
        (
            "net_error",
            "A",
            [("shot", "A"), ("bounce", None), ("shot", "B"), ("net", None)],
            [(0, 1, "in", _FIRST)],
            2,
            {"serve.double_fault_rate": 0, "serve.ace_rate": 0, "serve.first_in_rate": 1},
        ),
    ],
    ids=["double_fault", "return_error"],
)
def test_other_inferred_endings_rule_out_an_ace_by_the_same_classification(
    cause: str,
    winner: Side,
    contacts: list[tuple[str, Side | None]],
    attempts: list[tuple[int, int, str, str]],
    deciding: int,
    expected: dict[str, int],
) -> None:
    fixture = MatchFixture()
    _inferred_point(
        fixture,
        cause=cause,
        winner=winner,
        contacts=contacts,
        attempts=attempts,
        deciding=deciding,
    )
    _, cells = fixture.aggregate()
    for metric_id, value in expected.items():
        record = _metric(cells, metric_id, "A")
        assert (record.value, record.estimate_kind) == (value, "exact"), metric_id
    loser = "A" if winner == "B" else "B"
    assert _metric(cells, "point.terminal_cause_count", loser, terminal_cause=cause).value == 1
    assert _routes(_metric(cells, "serve.ace_rate", "A")) == {
        "point_rule_terminal_cause"
    }


def test_undecided_inferred_point_is_played_but_holds_its_winner() -> None:
    fixture = MatchFixture()
    _inferred_point(
        fixture,
        cause="unknown",
        winner=None,
        contacts=[("shot", "A"), ("bounce", None), ("shot", "B")],
        attempts=[(0, 1, "in", _FIRST)],
        deciding=None,
    )
    data, cells = fixture.aggregate()
    assert data.points[0].reason is None
    assert _metric(cells, "point.played_count", "A").value == 1
    assert _cell(cells, "point.win_rate", "A").unknown_by_reason == {
        "winner_unknown": 1
    }
    assert _cell(cells, "serve.ace_rate", "A").unknown_by_reason == {
        "ace_status_unknown": 1
    }
    # A legal serve call still answers the double-fault question.
    assert _metric(cells, "serve.double_fault_rate", "A").value == 0
