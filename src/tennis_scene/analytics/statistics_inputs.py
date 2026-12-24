"""Canonical point and contact inputs for metric populations."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, TypeVar

from src.tennis_scene.analytics.facts.context import Projection
from src.tennis_scene.analytics.facts.contracts import Decision, FactKind, FactLedger
from src.tennis_scene.analytics.facts.observations import project_pairs
from src.tennis_scene.analytics.facts.policy import FactPolicy
from src.tennis_scene.analytics.facts.readings import (
    ReadingMode,
    confirmed_facts,
    read_view,
    with_one_sided_outcomes,
)
from src.tennis_scene.analytics.facts.reviewed_teams import opening_team_reading
from src.tennis_scene.analytics.facts.sequence_path import SelectedPoint
from src.tennis_scene.analytics.facts.statistics_reading import StatisticsReading
from src.tennis_scene.analytics.geometry import (
    SERVE_SUBTYPES,
    nominal_landing_bins,
    readable_geometry_by_event,
)
from src.tennis_scene.analytics.identity.attribution import derive_shot_attributions
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.metrics import (
    ANNOTATED_SEQUENCE,
    MATCH_SEQUENCE_SOURCE,
    REVIEWED_SEQUENCE,
    MatchPointId,
)
from src.tennis_scene.analytics.point_outcome.auto_score import SCORE_EVIDENCE
from src.tennis_scene.analytics.positioning import position_zone
from src.tennis_scene.analytics.positioning_contract import POSITION_TABLE
from src.tennis_scene.analytics.profiles import CourtNetProfile
from src.tennis_scene.analytics.sequence_outcomes import (
    SEQUENCE_BINDING,
    events_for_point,
    reviewed_score_row,
)
from src.tennis_scene.analytics.shot_analysis import (
    ANALYSIS_STROKES,
    CONTACT_ZONES,
    ContactZoneEvidence,
    StrokeType,
    merged_contact_zone,
    stroke_type,
)
from src.tennis_scene.analytics.shot_outcomes import reviewed_out_subtype
from src.tennis_scene.analytics.statistics_attribution import (
    AttributionReader,
    Row,
    Tables,
    group_rows,
    only_known,
)
from src.tennis_scene.analytics.statistics_confirmation import (
    CONFIRMATION_POLICIES,
    ConfirmationRoute,
)
from src.tennis_scene.analytics.statistics_endings import estimate_endings
from src.tennis_scene.analytics.statistics_estimates import (
    EstimatedInput,
    contact_estimates,
)
from src.tennis_scene.analytics.statistics_geometry import (
    GeometryInputs,
    estimate_geometry,
)
from src.tennis_scene.analytics.statistics_identity import EstimatedAttributionReader
from src.tennis_scene.analytics.statistics_line_calls import (
    GEOMETRY_FIRST_SERVE_CONFLICT,
    GeometryLineCall,
    annotated_landing_call,
    geometry_line_decision,
)
from src.tennis_scene.analytics.statistics_outcome_gt import (
    GT_LABEL_MISSING,
    OUTCOME_GT_CAUSE_SOURCE,
    SOURCE_NOT_SELECTED,
    GtRef,
    OutcomeGtPolicy,
    PointOutcomeGt,
    attempt_gt_ref,
    overlay_serve_attempts,
    select_outcome_gt,
)
from src.tennis_scene.analytics.statistics_outcomes import (
    PointFacts,
    ShotFacts,
    bind_point,
    unassigned_shot,
)
from src.tennis_scene.analytics.statistics_path import (
    StatisticsPath,
    point_interval,
    point_on_path,
)
from src.tennis_scene.analytics.statistics_play import (
    PlayGeometry,
    estimate_play,
    finish_rally,
)
from src.tennis_scene.analytics.statistics_reviewed import ReviewedPlay
from src.tennis_scene.analytics.statistics_serves import (
    gt_released_context_hold,
    serve_context_hold,
    serve_number_evidence,
    serve_views,
)
from src.utils.tennis_scoring import Side

_T = TypeVar("_T")


@dataclass(frozen=True)
class Contact:
    views: tuple[ShotFacts, ...]
    point_id: int | None
    point_reason: str | None
    geometry: Row | None
    geometry_ids: tuple[int, ...] = ()
    identity_conflict: bool = False
    bins: dict[str, str] = field(default_factory=dict)
    bin_reasons: dict[str, str] = field(default_factory=dict)
    landing_call: str | None = None
    landing_route: ConfirmationRoute | None = None
    geometry_line_call_allowed: bool = True
    landing_outcome_gt: tuple[GtRef, ...] | None = None
    reference_line_call: GeometryLineCall | None = None
    reference_line_hold: str | None = None
    reference_second_serves: tuple[Row, ...] = ()
    zone: ContactZoneEvidence = ContactZoneEvidence(None, "shot_geometry_missing")
    shot_analysis_line_call: GeometryLineCall | None = None
    shot_analysis_line_hold: str | None = None
    nominal_landing_bins: dict[str, str] = field(default_factory=dict)
    first_serve_has_second_opportunity: bool = False
    estimates: tuple[EstimatedInput, ...] = ()
    role_estimates: tuple[EstimatedInput, ...] = ()
    immediate_estimates: tuple[EstimatedInput, ...] = ()
    estimated_line: GeometryLineCall | None = None
    estimated_line_hold: str | None = None
    geometry_inputs: GeometryInputs = field(default_factory=dict)
    alternate_landing: Row | None = None
    reviewed_out: EstimatedInput | None = None

    @property
    def disputed_landing(self) -> bool:
        """A reply can settle the shot without establishing a landing location."""
        return ConfirmationRoute.ESTIMATED_REPLY in self.immediate_routes

    @property
    def landing_geometry(self) -> Row | None:
        """Landing recovery must not change the view used for contact measurements."""
        return self.alternate_landing if self.alternate_landing is not None else self.geometry

    @property
    def line_estimates(self) -> tuple[EstimatedInput, ...]:
        call = self.estimated_line
        if call is None:
            return ()
        estimated = {item.row_id for item in self.geometry_inputs.get("line", ())}
        return tuple(
            EstimatedInput(
                "shot_geometry_features", row_id, "landing_result", "landing_line_call_unknown",
                "use_estimated_geometry" if row_id in estimated else "use_observed_geometry", call.result,
            )
            for row_id in call.shot_geometry_ids
        )

    @property
    def id(self) -> int:
        event_id: int = self.views[0].id
        return event_id

    @property
    def outcome_gt(self) -> tuple[GtRef, ...]:
        """GT labels behind this contact's terminal or serve result."""
        refs = {view.outcome_gt for view in self.views if view.outcome_gt}
        refs.update(self.role_gt)
        refs.update(
            ref for attempt in self.attempts if (ref := attempt_gt_ref(attempt))
        )
        return tuple(sorted(refs, key=lambda ref: ref.label_id))

    @property
    def context_gt(self) -> tuple[GtRef, ...]:
        """GT labels whose serve attempt released S3's context hold on this contact."""
        refs = {
            ref
            for attempt in self.attempts
            if gt_released_context_hold(attempt) is not None
            and (ref := attempt_gt_ref(attempt)) is not None
        }
        return tuple(sorted(refs, key=lambda ref: ref.label_id))

    @property
    def role_gt(self) -> tuple[GtRef, ...]:
        """GT labels that established a preceding legal serve for this return."""
        refs = {view.role_outcome_gt for view in self.views if view.role_outcome_gt}
        return tuple(sorted(refs, key=lambda ref: ref.label_id))

    @property
    def predicted(self) -> bool:
        return bool(self.views[0].event.get("event_source", "annotation") != "annotation")

    @property
    def role(self) -> str | None:
        role: str | None = only_known(view.role for view in self.views)
        return role

    @property
    def immediate(self) -> str | None:
        result: str | None = only_known(view.immediate for view in self.views)
        return result

    @property
    def immediate_routes(self) -> tuple[ConfirmationRoute, ...]:
        return tuple(
            sorted(
                {
                    view.immediate_route
                    for view in self.views
                    if view.immediate_route is not None
                    and view.excluded is None
                    and view.context_hold is None
                }
            )
        )

    @property
    def exclusion(self) -> str | None:
        return (
            only_known(view.excluded for view in self.views) or "excluded_annotation"
            if all(view.excluded is not None for view in self.views)
            else None
        )

    @property
    def subtype(self) -> str | None:
        subtype: str | None = only_known(view.event["subtype"] for view in self.views)
        return subtype

    @property
    def stroke(self) -> StrokeType | None:
        return stroke_type(self.subtype)

    @property
    def team(self) -> Side | None:
        return only_known(
            view.attribution.team for view in self.views if view.excluded is None
        )

    @property
    def player(self) -> str | None:
        player: str | None = only_known(
            view.attribution.player for view in self.views if view.excluded is None
        )
        return player

    def attribution_inputs(self, subject: str) -> tuple[EstimatedInput, ...]:
        return tuple(
            item for view in self.views if view.excluded is None
            for item in view.attribution.estimates_for(subject)
        )

    @property
    def analysis_exclusion(self) -> str | None:
        if self.role == "serve" or self.subtype in SERVE_SUBTYPES:
            return "serve_attempt"
        return self.exclusion

    @property
    def evidence_ids(self) -> tuple[int, ...]:
        return tuple(
            sorted(
                {
                    event_id
                    for view in self.views
                    for event_id in view.evidence_event_ids
                }
            )
        )

    @property
    def attempts(self) -> tuple[Row, ...]:
        rows = {
            view.attempt["id"]: view.attempt
            for view in self.views
            if view.attempt is not None
        }
        return tuple(rows[key] for key in sorted(rows))

    @property
    def eligibility_reason(self) -> str | None:
        if self.identity_conflict:
            return "overlapping_contact_conflict"
        if self.point_reason is not None:
            return self.point_reason
        context_holds = {view.context_hold for view in self.views if view.context_hold}
        if context_holds:
            return only_known(context_holds) or "overlapping_serve_context_conflict"
        if not any(
            view.event["status"] == "certain" and view.excluded is None
            for view in self.views
        ):
            return "contact_not_certain"
        if any(view.excluded == "service_let" for view in self.views):
            return "service_let_conflict"
        return None


def shot_analysis_coverage(contacts: Iterable[Contact]) -> dict[str, object]:
    strokes: Counter[str] = Counter()
    zones: Counter[str] = Counter()
    unknown_stroke: Counter[str] = Counter()
    missing_zones: Counter[str] = Counter()
    excluded: Counter[str] = Counter()
    volley_center = shots = 0
    for shot in contacts:
        exclusion = shot.analysis_exclusion
        stroke = shot.stroke
        if stroke is None and exclusion != "serve_attempt":
            unknown_stroke[exclusion or "shot_subtype_unknown"] += 1
        if exclusion is not None:
            excluded[exclusion] += 1
            continue
        shots += 1
        if stroke == "volley_center":
            volley_center += 1
        elif stroke is not None:
            strokes[stroke] += 1
        if shot.zone.zone is not None:
            zones[shot.zone.zone] += 1
        elif shot.zone.missing_reason is not None:
            missing_zones[shot.zone.missing_reason] += 1
    return {
        "analyzed_shots": shots,
        "by_stroke": dict.fromkeys(ANALYSIS_STROKES, 0) | dict(strokes),
        "by_zone": dict.fromkeys(CONTACT_ZONES, 0) | dict(zones),
        "zone_missing_by_reason": dict(missing_zones),
        "unknown_stroke": sum(unknown_stroke.values()),
        "unknown_stroke_by_reason": dict(unknown_stroke),
        "volley_center": volley_center,
        "excluded_by_reason": dict(excluded),
    }


@dataclass(frozen=True)
class CanonicalPoint:
    local: tuple[PointFacts, ...]
    key: MatchPointId | None
    clip_id: int
    reason: str | None
    shots: tuple[Contact, ...] = ()
    serve_attempt_id: int | None = None
    serve_attempt_ids: tuple[int, ...] = ()
    return_evidence_ids: tuple[int, ...] = ()
    unreturned_shot_id: int | None = None
    unreturned: bool | None = None
    rally_contact_ids: tuple[int, ...] | None = None
    rally_completed_ids: tuple[int, ...] | None = None
    score_hold_reason: str | None = None
    sequence: Row | None = None
    sequence_candidates: tuple[int, ...] = ()
    selected: SelectedPoint | None = None
    path_inputs: dict[str, EstimatedInput] = field(default_factory=dict)

    def path_estimates(self, *fields: str) -> tuple[EstimatedInput, ...]:
        return tuple(self.path_inputs[name] for name in fields if name in self.path_inputs)

    @property
    def id(self) -> int | None:
        return self.local[0].id if self.local else None

    @property
    def sequence_point_ids(self) -> tuple[int, ...]:
        if self.sequence is not None:
            return (int(self.sequence["id"]),)
        return self.sequence_candidates

    @property
    def inferred(self) -> bool:
        """Whether the point state machine, not a score ledger, produced it."""
        return any(
            point.row["outcome_prediction_id"] is not None
            or point.row.get("score_source") == MATCH_SEQUENCE_SOURCE
            for point in self.local
        )

    @property
    def winner(self) -> Side | None:
        return only_known(point.winner for point in self.local)

    @property
    def server(self) -> Side | None:
        return only_known(point.server for point in self.local)

    @property
    def server_identity(self) -> tuple[str | None, str | None]:
        holds = {view.server_player_hold for view in self.local if view.server_player_hold is not None}
        if holds:
            return None, next(iter(holds)) if len(holds) == 1 else "server_attribution_holds_conflict"
        players = {view.server_player for view in self.local if view.server_player is not None}
        if len(players) > 1:
            return None, "server_player_conflict"
        return next(iter(players), None), None

    def identity_inputs(self, field: str) -> tuple[EstimatedInput, ...]:
        return tuple(item for view in self.local for item in getattr(view, field))

    @property
    def pair_team_inputs(self) -> tuple[EstimatedInput, ...]:
        return (*self.identity_inputs("pair_estimates"), *self.identity_inputs("team_estimates"))

    @property
    def pairs(self) -> dict[str, Side | None]:
        return {
            pair: only_known(point.pairs.get(pair) for point in self.local)
            for pair in sorted({pair for point in self.local for pair in point.pairs})
        }

    @property
    def attempts(self) -> tuple[Row, ...]:
        rows = {
            attempt["id"]: attempt for point in self.local for attempt in point.attempts
        }
        return tuple(rows[key] for key in sorted(rows))

    @property
    def outcome_gt(self) -> tuple[GtRef, ...]:
        """GT labels the run's policy admitted for this point."""
        refs = {point.outcome_gt for point in self.local if point.outcome_gt}
        return tuple(sorted(refs, key=lambda ref: ref.label_id))

    @property
    def serve_outcome_gt(self) -> tuple[GtRef, ...]:
        refs = {ref for attempt in self.attempts if (ref := attempt_gt_ref(attempt))}
        return tuple(sorted(refs, key=lambda ref: ref.label_id))

    @property
    def terminal_from_gt(self) -> bool:
        """Whether the terminal cause and binding came from the outcome GT."""
        return any(
            point.cause_source == OUTCOME_GT_CAUSE_SOURCE for point in self.local
        )

    @property
    def contact_coverage_reason(self) -> str | None:
        if not self.local:
            return self.reason or "point_contact_bounds_unconfirmed"
        holds = [point.contact_coverage_reason for point in self.local]
        if None in holds:
            return None
        return only_known(holds) or "point_contact_coverage_unresolved"

    def pair_evidence(self, pair: str) -> tuple[int, ...]:
        team = self.pairs.get(pair)
        return tuple(
            sorted(
                {
                    row_id
                    for view in self.local
                    if team is not None and view.pairs.get(pair) == team
                    for row_id in view.pair_assignment_ids.get(pair, ())
                }
            )
        )


@dataclass(frozen=True)
class StatisticsInput:
    points: tuple[CanonicalPoint, ...]
    contacts: tuple[Contact, ...]
    local_points: dict[int, PointFacts]
    orphan_shot_groups: tuple[CanonicalPoint, ...]
    pairs: tuple[str, ...]
    players: tuple[str, ...]
    outcome_gt_policy: OutcomeGtPolicy | None = None
    outcome_gt_diagnostics: tuple[dict[str, Any], ...] = ()
    reading: StatisticsReading | None = None
    best_estimate: bool = False
    inactive_intervals: tuple[EstimatedInput, ...] = ()
    inactive_contacts: dict[tuple[int, str], EstimatedInput] = field(default_factory=dict)
    sequence_path: StatisticsPath | None = None


def estimated_position(row: Row) -> Row:
    """Read a statistical slot. Preserve the observed row and its source ID."""
    if row["winner_side"] is None:
        return row
    support = row.get("estimation_support") or {}
    membership: list[EstimatedInput] = []
    end_estimate = None
    sample = row
    if row["missing_reason"] == "point_end_unresolved" and (end := support.get("point_end")):
        sample = end
        end_estimate = EstimatedInput(
            "ball_events", end["event_id"], "point_end_event", "point_end_unresolved",
            "last_adopted_in_point_event", end["event_id"],
        )

    side = sample["side"]
    reason = sample["zone_missing_reason"]
    zone = sample.get("zone")
    rule = None
    if side is None and (pair := support.get("pair")):
        side = pair["side"]
        membership.append(EstimatedInput(
            "team_pair_assignments", pair["id"], "pair_key", "pair_assignment_unresolved",
            "nearest_complete_pair_interval_in_clip", pair["pair_key"],
        ))
        if pair["root_y"] is not None:
            zone = position_zone(pair["root_y"])
            rule = "zone_at_annotated_frame"

    if zone is None and side is not None:
        if (
            reason in {"timing_window_crosses_zone", "timing_window_outside_clip", "timing_window_position_missing"}
            and sample.get("y") is not None and sample["quality_json"]["position_valid"]
        ):
            zone = position_zone(sample["y"])
            rule = "zone_at_annotated_frame"
        elif reason in {"body_position_invalid", "player_not_observed"} and (window := support.get("window")):
            zone = window["zone"]
            rule = "zone_from_valid_window_frames"

    if end_estimate is None and not membership and rule is None:
        return row
    estimates = list(membership)
    if rule is not None:
        estimates.append(EstimatedInput(POSITION_TABLE, row["id"], "zone", reason, rule, zone))
    return {
        **row, "player_id": sample["player_id"], "side": side,
        "outcome": ("won" if row["winner_side"] == side else "lost") if side else None,
        "outcome_missing_reason": None if side else sample["outcome_missing_reason"],
        "zone": zone, "zone_missing_reason": reason if zone is None else None,
        "end_estimate": end_estimate, "membership_estimates": membership, "position_estimates": estimates,
    }


def _clip_key(clip: Row) -> tuple[float, float, str]:
    return clip["global_start_sec"], clip["global_end_sec"], clip["clip_id"]


def shot_geometry_by_event(tables: Tables) -> dict[int, Row]:
    """Read a single supported S4 geometry row per event."""
    by_event: dict[int, Row] = readable_geometry_by_event(tables["shot_geometry_features"])
    return by_event


def _source_order(shot: ShotFacts, clips: dict[int, Row]) -> tuple[float, int]:
    clip = clips[shot.event["clip_id"]]
    return clip["global_start_sec"] + shot.event["frame"] / clip["fps"], shot.id


def _physical_contacts(
    shots: Iterable[ShotFacts], clips: dict[int, Row]
) -> list[list[ShotFacts]]:
    """Group cross-clip copies using the S1 source-time sampling tolerance."""
    ordered = sorted(shots, key=lambda shot: _source_order(shot, clips))
    groups: list[list[ShotFacts]] = []
    for shot in ordered:
        clip = clips[shot.event["clip_id"]]
        time, _ = _source_order(shot, clips)
        matched = []
        for group in groups:
            for previous in group:
                other = clips[previous.event["clip_id"]]
                if (
                    clip["id"] != other["id"]
                    and max(clip["global_start_sec"], other["global_start_sec"])
                    < min(clip["global_end_sec"], other["global_end_sec"])
                    and abs(time - _source_order(previous, clips)[0])
                    <= 0.5 / clip["fps"] + 0.5 / other["fps"] + 1e-9
                ):
                    matched.append(group)
                    break
        for group in matched:
            groups.remove(group)
        groups.append([*(previous for group in matched for previous in group), shot])
    return groups


def _contact(
    group: list[ShotFacts],
    clips: dict[int, Row],
    geometry: dict[int, Row],
    point_id: int | None,
    reason: str | None,
    line_sources: tuple[str, ...] | None,
    geometry_reference: bool,
    profiles: dict[int, CourtNetProfile],
    best_estimate: bool = False,
    play_geometry: PlayGeometry | None = None,
) -> Contact:
    group.sort(
        key=lambda shot: (
            shot.excluded is not None,
            shot.event["status"] != "certain",
            _clip_key(clips[shot.event["clip_id"]]),
            shot.id,
        )
    )
    # Preserve the strict order for measurements even when a different view
    # supplies an estimated landing.
    observed = [shot for shot in group if shot.id in geometry and shot.excluded is None]
    observed.sort(key=lambda shot: geometry[shot.id]["landing_source_kind"] != "observed")
    measured = []
    by_row: dict[int, GeometryInputs] = {}
    recovered: set[int] = set()
    for shot in observed:
        row = geometry[shot.id]
        outside = clips[shot.event["clip_id"]].get("outside_play", ())
        if best_estimate:
            assert play_geometry is not None
            row = play_geometry.rows[shot.id]
            by_row[row["id"]] = play_geometry.inputs[shot.id]
            if row["id"] in play_geometry.recovered:
                recovered.add(row["id"])
        elif outside:
            row, inputs = estimate_geometry(
                row, profiles.get(row.get("profile_id")), outside_play=outside, practical=True,
            )
            by_row[row["id"]] = inputs
        measured.append(row)
    geometry = {row["ball_event_id"]: row for row in measured}
    representative = measured[0] if measured else None
    landing = min(measured, key=lambda row: (
        row["landing_source_kind"] != "observed", row["id"] not in recovered,
    ), default=None)
    axes = {axis for row in measured for axis in row["bins_json"]}
    bins = {}
    reasons = {}
    for axis in sorted(axes):
        candidates = [
            row["bins_json"].get(axis)
            for row in measured
            if not axis.startswith("landing_")
            or row["landing_source_kind"] == "observed"
            or row["id"] in recovered
        ]
        value = only_known(candidates)
        if value is not None:
            bins[axis] = value
        elif len({value for value in candidates if value is not None}) > 1:
            reasons[axis] = "overlapping_geometry_conflict"
    identity_conflict = (
        len({shot.event["clip_id"] for shot in group}) != len(group)
        or len({shot.event["subtype"] for shot in group if shot.event["subtype"]}) > 1
    )
    calls = []
    for shot in group:
        if (
            shot.excluded is not None or shot.context_hold is not None
            or (line_sources is not None and shot.immediate_source not in line_sources)
        ):
            continue
        if (call := annotated_landing_call(shot)) is not None:
            calls.append(call)
    policy = CONFIRMATION_POLICIES["conditional.landing_out_rate"]
    confirmed = [call for call, route in calls if route in policy.independent]
    landing_call = only_known(confirmed or [call for call, _ in calls])
    landing_route = policy.choose(
        route for call, route in calls if call == landing_call
    )
    geometry_allowed = line_sources is None or "geometry" in line_sources
    nonserve = all(shot.role != "serve" for shot in group)
    line_reference, line_hold, line_ids = (
        geometry_line_decision(group, geometry, recovered=recovered)
        if geometry_reference or geometry_allowed
        else (None, None, ())
    )
    if len(set(confirmed)) > 1:
        line_hold = "overlapping_reviewed_line_call_conflict"
    if play_geometry is not None and nonserve and geometry_allowed and not identity_conflict and not confirmed:
        # Practical bins still use admitted facts. Both readings must make the
        # same decision about whether this landing can enter those bins.
        group = play_geometry.prefer_reply(group)
    disputed = any(shot.immediate_route == ConfirmationRoute.ESTIMATED_REPLY for shot in group)
    if disputed:
        landing_call, landing_route = None, None
    estimate_line = best_estimate and landing_call is None and not disputed
    geometry_inputs: GeometryInputs = {}
    if by_row and representative is not None and landing is not None:
        contact_inputs = by_row.get(representative["id"], {})
        for field_name in ("contact", "contact_x_side", "outgoing_speed_mps", "contact_height_m"):
            if field_name in contact_inputs:
                geometry_inputs[field_name] = contact_inputs[field_name]
        # Conflicting bins still depend on the competing estimates.
        for axis in (*axes, "zone"):
            sources = tuple(item for fields in by_row.values() for item in fields.get(axis, ()))
            if sources:
                geometry_inputs[axis] = sources
        landing_inputs = by_row.get(landing["id"], {})
        if "landing" in landing_inputs:
            geometry_inputs["landing"] = landing_inputs["landing"]
        if "line" in landing_inputs:
            geometry_inputs["geometry_line"] = landing_inputs["line"]
        line_sources_used = tuple(item for key in line_ids for item in by_row.get(key, {}).get("line", ()))
        if line_sources_used:
            geometry_inputs["line"] = line_sources_used
    return Contact(
        tuple(group),
        point_id,
        reason,
        representative,
        tuple(sorted(row["id"] for row in measured)),
        identity_conflict,
        bins,
        reasons,
        landing_call,
        landing_route,
        geometry_allowed,
        reference_line_call=line_reference if geometry_reference else None,
        reference_line_hold=line_hold if geometry_reference else None,
        estimated_line=line_reference if estimate_line and line_hold is None else None,
        estimated_line_hold=line_hold if estimate_line else None,
        geometry_inputs=geometry_inputs,
        alternate_landing=landing if landing is not representative else None,
        zone=merged_contact_zone(measured),
        shot_analysis_line_call=line_reference if nonserve and geometry_allowed else None,
        shot_analysis_line_hold=line_hold if nonserve and geometry_allowed else None,
        nominal_landing_bins=nominal_landing_bins(landing, profiles),
        estimates=tuple(item for shot in group if shot.excluded is None for item in contact_estimates(shot.event)),
        role_estimates=tuple(item for shot in group if shot.excluded is None for item in shot.role_estimates),
        immediate_estimates=tuple(item for shot in group if shot.excluded is None for item in shot.immediate_estimates),
    )

def _point_reason(local: Sequence[PointFacts], key: MatchPointId | None) -> str | None:
    if (hold := local[0].row.get("evidence_json", {}).get(SEQUENCE_BINDING, {}).get("hold_reason")) is not None:
        return str(hold)
    inferred = all(
        point.row["outcome_prediction_id"] is not None
        or point.row.get("score_source") == MATCH_SEQUENCE_SOURCE
        for point in local
    )
    if not inferred and not any(
        point.confirmed_outcome for point in local
    ):
        return "score_not_confirmed"
    if key is None:
        return "point_identity_unknown"
    for name in ("winner", "server"):
        values = {getattr(point, name) for point in local} - {None}
        if len(values) > 1:
            return (
                "conflicting_inferred_outcomes"
                if inferred
                else "conflicting_confirmed_scores"
            )
    return None


def _inference_reason(clip: Row) -> str:
    """Explain why an automatic contact belongs to no inferred point."""
    inference = clip["metadata_json"].get("point_inference")
    if inference is None:
        return "point_inference_unavailable"
    return str(inference["missing_reason"] or "outside_inferred_points")


def _agreed_ids(
    sequences: Iterable[tuple[int, ...] | None],
    aliases: dict[int, int],
) -> tuple[int, ...] | None:
    agreed: tuple[int, ...] | None = only_known(
        tuple(sorted({aliases[shot_id] for shot_id in sequence}))
        for sequence in sequences
        if sequence is not None
    )
    return agreed


def _score_hold(point: PointFacts) -> str | None:
    evidence = point.row.get("evidence_json", {})
    binding = evidence.get(SEQUENCE_BINDING) or evidence.get(SCORE_EVIDENCE, {})
    hold: str | None = binding.get("hold_reason")
    return hold


def _with_second_opportunity(contact: Contact, seconds: tuple[Row, ...]) -> Contact:
    if contact.role != "serve" or not any(
        attempt["serve_number"] == 1 and serve_number_evidence(attempt)[1] is None
        for attempt in contact.attempts
    ):
        return contact
    reference = contact.reference_line_call
    if contact.estimated_line is not None and contact.estimated_line.result == "in":
        contact = replace(contact, estimated_line=None, estimated_line_hold=GEOMETRY_FIRST_SERVE_CONFLICT)
    if reference is not None and reference.result == "in":
        return replace(
            contact, first_serve_has_second_opportunity=True,
            reference_line_hold=GEOMETRY_FIRST_SERVE_CONFLICT, reference_second_serves=seconds,
        )
    return replace(contact, first_serve_has_second_opportunity=True)


def _canonical(
    local: list[PointFacts],
    key: MatchPointId | None,
    clips: dict[int, Row],
    geometry: dict[int, Row],
    line_sources: tuple[str, ...] | None,
    geometry_reference: bool,
    profiles: dict[int, CourtNetProfile],
    sequence: Row | None = None,
    best_estimate: bool = False,
    play_geometry: PlayGeometry | None = None,
) -> CanonicalPoint:
    local.sort(
        key=lambda point: (
            not point.confirmed_outcome,
            _clip_key(point.clip),
            point.id,
        )
    )
    root = local[0]
    reason = _point_reason(local, key)
    contacts = tuple(
        sorted(
            (
                _contact(group, clips, geometry, root.id, reason, line_sources, geometry_reference, profiles,
                         best_estimate=best_estimate, play_geometry=play_geometry)
                for group in _physical_contacts(
                    (shot for point in local for shot in point.shots), clips
                )
            ),
            key=lambda contact: _source_order(contact.views[0], clips),
        )
    )
    if best_estimate and root.reviewed_play is not None:
        contacts = tuple(
            replace(shot, reviewed_out=estimate) if (estimate := reviewed_out_subtype(shot)) else shot
            for shot in contacts
        )
    second_serves = {
        attempt["id"]: attempt for point in local for attempt in point.attempts
        if attempt["serve_number"] == 2 and serve_number_evidence(attempt)[1] is None
    }
    if second_serves:
        confirmed_seconds = tuple(second_serves[key] for key in sorted(second_serves))
        contacts = tuple(
            _with_second_opportunity(contact, confirmed_seconds) for contact in contacts
        )
    aliases = {shot.id: contact.id for contact in contacts for shot in contact.views}
    legal_by_id = {
        attempt["id"]: attempt
        for point in local
        for attempt in point.attempts
        if attempt["result"] == "in" and serve_context_hold(attempt) is None
    }
    legal = list(legal_by_id.values())
    linked_serves = {
        aliases[attempt["ball_event_id"]]
        for attempt in legal
        if attempt["ball_event_id"] in aliases
    }
    if len(linked_serves) > 1 or any(
        sum(attempt["id"] in legal_by_id for attempt in point.attempts) > 1
        for point in local
    ):
        legal = []
    if not legal:
        legal = [
            attempt for point in local if point.estimated_legal_serve is not None
            for attempt in point.attempts if attempt["id"] == point.estimated_legal_serve
        ]
    if legal:
        legal.sort(
            key=lambda attempt: (
                attempt["ball_event_id"] is None,
                attempt["source_kind"] != "manual_confirmed",
                attempt["id"],
            )
        )
    unreturned = only_known(point.unreturned for point in local)
    unreturned_shot = only_known(
        aliases[point.unreturned_shot_id]
        for point in local
        if point.unreturned_shot_id is not None
    )
    if unreturned_shot is None and unreturned is True:
        unreturned = None
    return CanonicalPoint(
        tuple(local),
        key,
        root.clip["id"],
        reason,
        contacts,
        legal[0]["id"] if legal else None,
        tuple(sorted(attempt["id"] for attempt in legal)),
        tuple(
            sorted(
                {event_id for point in local for event_id in point.return_evidence_ids}
            )
        ),
        unreturned_shot,
        unreturned,
        _agreed_ids((point.rally_contact_ids for point in local), aliases),
        _agreed_ids((point.rally_completed_ids for point in local), aliases),
        score_hold_reason=only_known(_score_hold(point) for point in local),
        sequence=sequence,
    )


def _gt_for_fact(
    labels: dict[int, PointOutcomeGt], allowed: tuple[str, ...]
) -> dict[int, PointOutcomeGt]:
    return {
        point_id: label if label.label["label_source_kind"] in allowed
        else replace(label, hold=SOURCE_NOT_SELECTED)
        for point_id, label in labels.items()
    }


def _estimate_annotations(
    clips: dict[int, Row], events: list[Row],
) -> tuple[list[Row], dict[int, EstimatedInput]]:
    outside: dict[int, EstimatedInput] = {}
    selected = []
    for event in events:
        clip = clips[event["clip_id"]]
        interval = next((item for item in clip["outside_play"]
                         if item.value[0] <= event["frame"] < item.value[1]), None)
        if interval is not None:
            outside[event["id"]] = interval
            clip["omitted_contact_frames"].append(event["frame"])
            clip["omitted_events"][event["source_event_id"]] = interval
            continue
        if (
            event["kind"] == "shot" and event["adopted"] is True
            and event["in_point"] and event["statistical_eligible"]
            and event["status"] in ("probable", "uncertain")
        ):
            event = {**event, "estimated_from_status": event["status"], "status": "certain"}
        selected.append(event)
    return selected, outside


def _inactive_serves(
    events: list[Row], attempts_by_event: dict[int, Row], outside: dict[int, EstimatedInput],
) -> dict[int, list[tuple[int, EstimatedInput]]]:
    """Keep the intervals that removed otherwise countable deliveries from point order."""
    omitted: dict[int, list[tuple[int, EstimatedInput]]] = {}
    for event in events:
        key = event["id"]
        if key not in outside or event["point_id"] is None or event["kind"] != "shot":
            continue
        if not (event["in_point"] and event["adopted"] and event["statistical_eligible"]):
            continue
        attempt = attempts_by_event.get(key)
        if attempt is None and event["subtype"] not in SERVE_SUBTYPES:
            continue
        if attempt is not None and attempt["result"] == "let":
            continue
        omitted.setdefault(event["point_id"], []).append((key, outside[key]))
    return omitted


def statistics_input(
    tables: Tables, *, input_policy: InputPolicy | None = None,
    confirmed_outcomes: frozenset[int] = frozenset(),
    line_sources: tuple[str, ...] | None = None,
    ledger: FactLedger | None = None,
    reading: StatisticsReading | None = None,
) -> StatisticsInput:
    """Bind points and contacts to the selected observations and outcome GT."""
    if ledger is not None:
        if reading is not None:
            raise ValueError("Supply a fact ledger or an existing statistics reading")
        reading = StatisticsReading(read_view(ledger, ReadingMode.STRICT), ledger.records)
    best_estimate = input_policy is not None and input_policy.best_estimate
    if best_estimate and reading is not None and reading.policy is not None:
        raise ValueError("Choose best estimates or a fact policy")
    clips = {row["id"]: row for row in tables["clips"]}
    geometry = shot_geometry_by_event(tables)
    if reading is not None:
        geometry = {key: reading.landing(row) for key, row in geometry.items()}
    profiles = {
        row["id"]: CourtNetProfile.from_record(row)
        for row in tables.get("court_net_profiles", ())
    }
    event_rows = tables["ball_events"]
    path = None
    path_inputs: dict[int, dict[str, EstimatedInput]] = {}
    outside: dict[int, EstimatedInput] = {}
    inactive_intervals: list[EstimatedInput] = []
    if best_estimate:
        assert input_policy is not None
        if input_policy.mode == ANNOTATED_SEQUENCE:
            path = StatisticsPath.select(tables)
            event_rows = path.assign(event_rows)
        if "annotation" in input_policy.sources["events"] and any(
            "inactive_ball_intervals" not in clip["metadata_json"] for clip in clips.values()
        ):
            raise ValueError("Best estimates require recorded inactive_ball_intervals. Reingest the pinned match.")
        for key, clip in clips.items():
            ranges = clip["metadata_json"].get("inactive_ball_intervals", ())
            intervals = tuple(
                EstimatedInput("clips", key, f"inactive_ball_intervals/{index}",
                               "no_active_ball", "outside_play_no_contact", [start, stop])
                for index, (start, stop) in enumerate(ranges)
            )
            clips[key] = {**clip, "outside_play": intervals, "omitted_contact_frames": [], "omitted_events": {}}
            inactive_intervals.extend(intervals)
        event_rows, outside = _estimate_annotations(clips, event_rows)
    if reading is not None:
        event_rows = [
            event if "estimated_from_status" in event else reading.contact(event)
            for event in event_rows
        ]
    attribution_inputs = _practical_attributions(tables, event_rows, reading)
    reader = (
        EstimatedAttributionReader(attribution_inputs, event_rows, reading)
        if best_estimate else AttributionReader(attribution_inputs, reading)
    )
    events = group_rows(event_rows, "clip_id")
    outcome_gt = input_policy.outcome_gt if input_policy is not None else None
    if line_sources is None and input_policy is not None:
        line_sources = input_policy.sources["line_call"]
    geometry_reference = input_policy is not None and input_policy.geometry_line_call_reference
    if geometry_reference and line_sources is not None and "geometry" not in line_sources:
        raise ValueError("Geometry line-call references require geometry in line_call sources")
    diagnostic_geometry = geometry if line_sources is None or "geometry" in line_sources else {}
    play_geometry = PlayGeometry.bind(event_rows, clips, geometry, profiles) if best_estimate else None
    decisions = play_geometry if play_geometry is not None and diagnostic_geometry else PlayGeometry()
    gt_points = select_outcome_gt(tables, outcome_gt)
    terminal_gt = _gt_for_fact(gt_points, input_policy.sources["terminal_cause"]) if input_policy else {}
    serve_gt = _gt_for_fact(gt_points, input_policy.sources["serve_attempt"]) if input_policy else {}
    reviewed = input_policy is not None and input_policy.mode == REVIEWED_SEQUENCE
    reviewed_by_clip: dict[int, Row] = {}
    reviewed_release: Row = {}
    reviewed_pairs = {}
    if reviewed:
        [reviewed_release] = tables["point_outcome_gt_releases"]
        reviewed_by_clip = {label["clip_id"]: label for label in tables["point_outcome_gt_labels"]}
        if reading is None:
            projection = Projection(tables)
            project_pairs(projection, reviewed_labels=reviewed_by_clip.values())
            reviewed_pairs = opening_team_reading(confirmed_facts(projection.records.values()))
        else:
            reviewed_pairs = opening_team_reading(reading.adopted.values())
        for point_id, picked in gt_points.items():
            binding = picked.label["evidence_json"][SEQUENCE_BINDING]
            if binding["hold_reason"] is not None:
                serve_gt.pop(point_id, None)
            if (hold := binding["hold_reason"] or binding["terminal_hold_reason"]) is not None:
                terminal_gt[point_id] = replace(terminal_gt[point_id], hold=hold)
    if reading is not None:
        terminal_gt = {
            point_id: replace(
                picked,
                label={
                    **picked.label,
                    "terminal_cause": reading.value(
                        FactKind.TERMINAL_CAUSE, "point_outcome_gt_labels", picked.label["id"],
                    ) or "unknown",
                },
            )
            for point_id, picked in terminal_gt.items()
        }
    overlaid, gt_diagnostics = overlay_serve_attempts(
        tables["serve_attempts"], serve_gt
    )
    if reading is not None:
        overlaid = [reading.serve(row) for row in overlaid]
    attempts, attempts_by_event = serve_views({**tables, "serve_attempts": overlaid})
    if outside:
        for point_id, rows in attempts.items():
            attempts[point_id] = [
                row for row in rows if row["ball_event_id"] not in outside
                or any(other["ball_event_id"] not in outside
                       for other in row["evidence_json"].get("overlapping_observations", ()))
            ]
    sequence_rows = tables.get("match_sequence_points", [])
    sequence_by_point = {row["point_id"]: row for row in sequence_rows if row["point_id"] is not None}
    sequence_by_clip = group_rows(sequence_rows, "clip_id") if reviewed else {}
    review_frames = {event["id"]: event["frame"] for event in tables["ball_events"]} if reviewed and best_estimate else {}
    inactive_serves = _inactive_serves(tables["ball_events"], attempts_by_event, outside) if reviewed and outside else {}
    reviewed_ends: dict[int, int] = {}
    points = group_rows(tables["points"], "clip_id")
    groups: dict[MatchPointId | int, list[PointFacts]] = {}
    placeholders = []
    linked_ids: set[int] = set()
    for clip in sorted(clips.values(), key=_clip_key):
        in_clip = points.get(clip["id"], [])
        if reviewed:
            label = reviewed_by_clip[clip["id"]]
            point_id = label["point_id"]
            if point_id is None:
                hold = label["evidence_json"][SEQUENCE_BINDING]["hold_reason"]
                placeholders.append(CanonicalPoint(
                    (), None, clip["id"], hold, score_hold_reason=hold,
                    sequence_candidates=tuple(row["id"] for row in sequence_by_clip[clip["id"]]),
                ))
                continue
            in_clip = [point for point in in_clip if point["id"] == point_id]
        ordered = sorted(
            events.get(clip["id"], ()), key=lambda event: (event["frame"], event["id"])
        )
        for point in in_clip:
            review = None
            if reviewed:
                point = reviewed_score_row(point, reviewed_by_clip[point["clip_id"]], reviewed_release)
            if reading is not None:
                label_id = reviewed_by_clip[point["clip_id"]]["id"] if reviewed else None
                point = reading.point(point, label_id)
            if path is not None and (selected := path.by_point.get(point["id"])) is not None:
                point, path_inputs[point["id"]] = point_on_path(point, selected, ordered, reader)
            if reviewed and best_estimate:
                binding = point["evidence_json"][SEQUENCE_BINDING]
                if binding["hold_reason"] is None:
                    projection_row = sequence_by_point[point["id"]]
                    if projection_row["id"] != binding["projection_id"]:
                        raise ValueError("Reviewed binding does not match the sequence projection")
                    review = ReviewedPlay(
                        gt_points[point["id"]], projection_row, review_frames,
                        has_recorded_end=point["end_frame"] is not None,
                        inactive_serves=tuple(inactive_serves.get(point["id"], ())),
                        doubles=only_known(
                            pair["evidence_json"].get("players_per_side")
                            for pair in reader.pairs.get(clip["id"], ())
                        ) == 2,
                    )
                    point, bounds = point_interval(point, ordered, required_frames=review.cited_frames())
                    if bounds is not None:
                        path_inputs[point["id"]] = {"bounds": bounds}
                    if point["end_frame"] is not None:
                        reviewed_ends[clip["id"]] = point["end_frame"]
            point_events = events_for_point(ordered, point, len(in_clip))
            bound = bind_point(
                point,
                clip,
                point_events,
                attempts.get(point["id"], ()),
                attempts_by_event,
                reader,
                diagnostic_geometry,
                terminal_gt.get(point["id"]),
                confirmed_outcome=point["id"] in confirmed_outcomes,
                best_estimate=best_estimate,
                sequence=sequence_by_point.get(point["id"]),
                reviewed_pairs=reviewed_pairs.get(point["id"]),
                reviewed_play=review,
            )
            if reviewed and (hold := point["evidence_json"][SEQUENCE_BINDING]["hold_reason"]) is not None:
                bound = replace(bound, cause_unknown_reason=hold)
            if (
                outcome_gt is not None
                and point["id"] not in gt_points
                and bound.cause is None
                and (not reviewed or bound.cause_unknown_reason is None)
            ):
                bound = replace(bound, cause_unknown_reason=GT_LABEL_MISSING)
            bound = replace(
                bound,
                shots=tuple(
                    shot
                    for shot in bound.shots
                    if shot.event["point_id"] is not None
                    or (len(in_clip) == 1 and not shot.event["adopted"])
                ),
            )
            if path is not None and point["id"] in path.by_point:
                bound = estimate_play(bound, point_events, decisions, profiles)
                support = path_inputs[point["id"]]
                if support:
                    bound = replace(bound, play_inputs={**bound.play_inputs, "path": tuple(support.values())})
            elif review is not None:
                bound = estimate_play(bound, point_events, decisions, profiles)
            linked_ids.update(shot.id for shot in bound.shots)
            key = point["match_point_key"]
            identity = (
                MatchPointId(point["match_context_id"], key)
                if key is not None
                else point["id"]
            )
            groups.setdefault(identity, []).append(bound)
        if not in_clip and not sequence_rows:
            status = (clip["metadata_json"].get("human_annotation_score") or {}).get(
                "status"
            )
            reason = (
                _inference_reason(clip)
                if "scene_assembly" in clip["metadata_json"]
                else f"score_{status}" if status else "score_missing"
            )
            placeholders.append(
                CanonicalPoint(
                    (), None, clip["id"], reason,
                    score_hold_reason=clip["metadata_json"].get(SCORE_EVIDENCE, {}).get("hold_reason"),
                )
            )
    # The separate practical estimate reads bins and measurements from its
    # admitted ledger facts, including the original reason for a missing zone.
    estimate_shots = best_estimate and not (reading is not None and reading.practical)
    if isinstance(reader, EstimatedAttributionReader):
        completed = reader.complete_points(view for group in groups.values() for view in group)
        groups = {key: [completed[view.id] for view in group] for key, group in groups.items()}
    if path is not None:
        endings = estimate_endings(
            (view for group in groups.values() for view in group), path.by_point, decisions,
        )
        groups = {key: [finish_rally(endings[view.id]) for view in group] for key, group in groups.items()}
    elif reviewed and best_estimate:
        groups = {
            key: [finish_rally(view) if view.reviewed_play is not None else view for view in group]
            for key, group in groups.items()
        }
    canonical = [
        _canonical(
            local, key if isinstance(key, MatchPointId) else None,
            clips, geometry, line_sources, geometry_reference, profiles, sequence_by_point.get(local[0].id),
            best_estimate=estimate_shots, play_geometry=play_geometry,
        )
        for key, local in groups.items()
    ]
    if path is not None or path_inputs:
        canonical = [
            replace(point, selected=path.by_point[point.id] if path is not None else None,
                    path_inputs=path_inputs[point.id])
            if point.id is not None and point.id in path_inputs else point
            for point in canonical
        ]
    canonical.extend(placeholders)
    canonical.extend(
        CanonicalPoint(
            (), None, row["clip_id"], row["evidence"]["hold_reason"],
            score_hold_reason=row["evidence"]["hold_reason"], sequence=row,
        )
        for row in sequence_rows if not reviewed and row["point_id"] is None
    )
    canonical.sort(
        key=lambda point: (
            _clip_key(clips[point.clip_id]),
            point.local[0].row["start_frame"] or 0 if point.local else 0,
            point.id or 0,
        )
    )
    contacts = [shot for point in canonical for shot in point.shots]
    sequence_candidates = {
        (option["clip_id"], source_id)
        for option in tables.get("match_sequence_options", [])
        if option["status"] == "supported" and option["evidence"]["point"]
        for source_id in option["evidence"]["source_event_ids"]
    }
    orphans: dict[int, list[Contact]] = {}
    selected_clips = {pick.option["clip_id"] for pick in path.by_point.values()} if path is not None else set()
    outside_by_clip: dict[int, list[int]] = {}
    for event in event_rows:
        if event["kind"] == "shot" and event["id"] not in linked_ids:
            shot = unassigned_shot(event, reader.shot(event))
            end = reviewed_ends.get(event["clip_id"])
            outside_review = end is not None and event["frame"] > end and event["adopted"] is False
            selected_clip = event["clip_id"] in selected_clips or outside_review
            if event["point_id"] is not None:
                shot = replace(shot, excluded="outside_point_bounds")
            elif (event["clip_id"], event["source_event_id"]) in sequence_candidates and (
                not selected_clip or event["adopted"]
            ):
                shot = replace(shot, excluded=None, context_hold="point_correspondence_unresolved")
            contact = _contact(
                [shot],
                clips,
                geometry,
                None,
                _inference_reason(clips[event["clip_id"]])
                if event.get("event_source", "annotation") != "annotation"
                else "point_assignment_unknown",
                line_sources,
                geometry_reference,
                profiles,
                best_estimate=estimate_shots, play_geometry=play_geometry,
            )
            contacts.append(contact)
            # Keep excluded annotations in the contact audit. They cannot form
            # an additional point alongside the selected scoring path.
            if not selected_clip or contact.exclusion is None:
                orphans.setdefault(event["clip_id"], []).append(contact)
            else:
                outside_by_clip.setdefault(event["clip_id"], []).append(contact.id)
    if outside_by_clip:
        excluded = {
            key: EstimatedInput("clips", key, "outside_point_shot_ids", "point_assignment_unknown",
                                "exclude_outside_selected_points", sorted(ids))
            for key, ids in outside_by_clip.items()
        }
        canonical = [
            replace(point, path_inputs={**point.path_inputs, "outside_shots": excluded[point.clip_id]})
            if point.clip_id in excluded and (point.selected is not None or point.clip_id in reviewed_ends) else point
            for point in canonical
        ]
    orphan_groups = tuple(
        CanonicalPoint((), None, clip_id, "point_assignment_unknown", tuple(shots))
        for clip_id, shots in sorted(orphans.items())
    )
    return StatisticsInput(
        tuple(canonical),
        tuple(sorted(contacts, key=lambda shot: shot.id)),
        {point.id: point for group in groups.values() for point in group},
        orphan_groups,
        tuple(
            sorted(
                {
                    row["pair_key"]
                    for row in tables["team_pair_assignments"]
                    if row["pair_key"]
                }
            )
        ),
        tuple(sorted(reader.players)),
        outcome_gt,
        tuple(gt_diagnostics),
        reading,
        best_estimate,
        tuple(inactive_intervals),
        {(event["clip_id"], event["source_event_id"]): outside[event["id"]]
         for event in tables["ball_events"] if event["id"] in outside},
        path,
    )


def practical_input(
    tables: Tables, ledger: FactLedger, input_policy: InputPolicy | None,
    policy: FactPolicy | None,
) -> StatisticsInput:
    """Bind the practical view once for all the statistics and row projections."""
    if policy is not None and input_policy is not None and input_policy.best_estimate:
        raise ValueError("Choose best estimates or a fact policy")
    if (
        policy is not None and input_policy is not None
        and input_policy.mode in (ANNOTATED_SEQUENCE, REVIEWED_SEQUENCE)
        and policy.statistics_mode != input_policy.mode
    ):
        raise ValueError(f"Use a fact policy audited in statistics mode {input_policy.mode}")
    mode = ReadingMode.PRACTICAL if policy is not None else ReadingMode.STRICT
    view = read_view(ledger, mode, policy)
    if input_policy is not None and input_policy.best_estimate:
        view = with_one_sided_outcomes(view, ledger)
    reading = StatisticsReading(view, ledger.records, practical=True, policy=policy)
    return statistics_input(tables, input_policy=input_policy, reading=reading)


def align_practical_contacts(
    strict: Sequence[Contact], practical: Sequence[Contact],
) -> dict[int, Contact]:
    """Use the strict contact ID when both readings share an event view."""
    by_view = {view.id: contact for contact in strict for view in contact.views}
    aligned: dict[int, Contact] = {}
    for contact in practical:
        aliases = [by_view[view.id] for view in contact.views if view.id in by_view]
        matched = next((row for row in aliases if row.id == contact.id), aliases[0] if aliases else None)
        key = matched.id if matched is not None else contact.id
        if key in aligned:
            raise ValueError("The ledger readings group a contact into incompatible Web rows")
        aligned[key] = contact
    return aligned


def _practical_attributions(
    tables: Tables, events: list[Row], reading: StatisticsReading | None,
) -> Tables:
    if reading is None or not reading.practical or not any(
        entry.original.decision == Decision.HELD and entry.original.kind in (
            FactKind.SHOT_HITTER, FactKind.PLAYER_IDENTITY, FactKind.COURT_PAIR,
        ) for entry in reading.adopted.values()
    ):
        return tables
    hitters = []
    for row in tables["shot_hitter_estimates"]:
        entry = reading.admission(FactKind.SHOT_HITTER, "shot_hitter_estimates", row["id"])
        prediction = entry.original.prediction if entry is not None else None
        if prediction is None:
            hitters.append(row)
            continue
        index = int(prediction.source.field.removeprefix("candidates_json/"))
        candidate = row["candidates_json"][index]
        hitters.append({
            **row, "resolution_status": "resolved", "local_player_id": candidate["local_player_id"],
            "local_player_index": candidate["local_player_index"],
        })
    derived = derive_shot_attributions({
        **tables, "ball_events": events, "shot_hitter_estimates": hitters,
        "player_identity_maps": [reading.identity(row) for row in tables["player_identity_maps"]],
        "team_pair_assignments": [reading.pair(row) for row in tables["team_pair_assignments"]],
    })
    return {**tables, "shot_attributions": derived}
