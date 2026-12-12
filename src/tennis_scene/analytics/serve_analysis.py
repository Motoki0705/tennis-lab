"""Project serve attempts from canonical contacts, geometry and the reviewed ledger."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from math import isfinite
from typing import Generic, Literal, TypeVar, cast

from src.tennis_scene.analytics.events import statistically_eligible
from src.tennis_scene.analytics.facts.contracts import FactKind
from src.tennis_scene.analytics.facts.metric_evidence import PracticalSource
from src.tennis_scene.analytics.facts.statistics_reading import (
    StatisticsReading,
    practical_sources,
)
from src.tennis_scene.analytics.geometry import DEFINITION_VERSION
from src.tennis_scene.analytics.input_policy import match_scoring_rules
from src.tennis_scene.analytics.metrics import MATCH_SEQUENCE_SOURCE
from src.tennis_scene.analytics.profiles import CourtNetProfile
from src.tennis_scene.analytics.sequence_outcomes import SEQUENCE_BINDING
from src.tennis_scene.analytics.serve_conditions import (
    SERVE_COURSE_VALUES,
    SERVE_TYPE_VALUES,
    ServeCourse,
    ServePointOutcome,
    ServeSide,
    ServeType,
)
from src.tennis_scene.analytics.shot_outcomes import (
    GEOMETRY_OUTCOME_CONFLICT,
    ShotOutcomeKind,
    practical_landing,
)
from src.tennis_scene.analytics.statistics_attribution import Row, Tables, only_known
from src.tennis_scene.analytics.statistics_confirmation import (
    CONFIRMATION_POLICIES,
    NUMBER_DEPENDS_ON_RESULT,
    OUTCOME_DEPENDENT_CONFIRMATION,
    ConfirmationRoute,
)
from src.tennis_scene.analytics.statistics_estimates import EstimatedInput
from src.tennis_scene.analytics.statistics_geometry import geometry_input
from src.tennis_scene.analytics.statistics_inputs import (
    CanonicalPoint,
    Contact,
    StatisticsInput,
    shot_geometry_by_event,
)
from src.tennis_scene.analytics.statistics_outcome_gt import SERVE_GT_CONFLICT
from src.tennis_scene.analytics.statistics_serves import (
    serve_context_hold,
    serve_number_evidence,
    serve_outcome_route,
)
from src.tennis_scene.human_annotation.project import count_from_dict
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import CourtEnd, ScoreCount, Side, game_rule

ServeNumber = Literal[1, 2]
ServeResult = Literal["in", "fault", "let"]
ANNOTATED_SERVICE_LET = "annotated_service_let"
T = TypeVar("T")


@dataclass(frozen=True)
class Fact(Generic[T]):
    value: T | None
    missing_reason: str | None = None
    estimates: tuple[EstimatedInput, ...] = ()

    def __post_init__(self) -> None:
        if (self.value is None) == (self.missing_reason is None):
            raise ValueError("A serve fact needs either a value or a missing reason")


@dataclass(frozen=True)
class ServeScore:
    server: Side | None = None
    winner: Side | None = None
    before: ScoreCount | None = None
    source_sha256: str | None = None
    label_ids: tuple[int, ...] = ()
    hold: str | None = None
    estimates: dict[str, EstimatedInput] = field(default_factory=dict)


@dataclass(frozen=True)
class ServeOutcome:
    result: ServeResult | None
    kind: ShotOutcomeKind
    source: str | None
    hold_reason: str | None = None


@dataclass(frozen=True)
class Serve:
    point: CanonicalPoint | None
    shot: Contact | None
    attempts: tuple[Row, ...]
    attempt_conflicts: tuple[str, ...]
    score: ServeScore
    score_side: ServeSide | None
    contact_side: ServeSide | None
    server_end: CourtEnd | None
    side: Fact[ServeSide]
    number: Fact[ServeNumber]
    number_basis: str | None
    number_restriction: str | None
    serve_type: Fact[ServeType]
    result: Fact[ServeResult]
    annotated_let_event_ids: tuple[int, ...]
    point_outcome: Fact[ServePointOutcome]
    course: Fact[ServeCourse]
    practical_course: Fact[ServeCourse]
    practical_course_sources: tuple[PracticalSource, ...]
    speed_kmh: Fact[float]
    practical_speed_sources: tuple[PracticalSource, ...] = ()

    @property
    def practical_result_sources(self) -> tuple[PracticalSource, ...]:
        attempt = self.attempt
        return tuple(attempt.get("practical_result_sources", ())) if attempt is not None else ()

    @property
    def attempt(self) -> Row | None:
        return self.attempts[0] if len(self.attempts) == 1 else None

    @property
    def attempt_id(self) -> int | None:
        attempt = self.attempt
        return int(attempt["id"]) if attempt is not None else None

    @property
    def event_ids(self) -> tuple[int, ...]:
        return tuple(sorted(view.id for view in self.shot.views)) if self.shot else ()

    @property
    def player(self) -> Fact[str]:
        point_player, hold = self.point.server_identity if self.point is not None else (None, None)
        if hold is not None:
            return Fact(None, hold)
        if self.shot is not None and self.shot.identity_conflict:
            return Fact(None, "server_player_conflict")
        contacts = [
            view.attribution for view in self.shot.views
            if view.excluded in (None, "service_let")
        ] if self.shot is not None else []
        if self.score.server is not None and any(
            actor.team not in (None, self.score.server) for actor in contacts
        ):
            return Fact(None, "server_contact_team_conflict")
        players = {player for player in (point_player, *(actor.player for actor in contacts)) if player is not None}
        if len(players) > 1:
            return Fact(None, "server_player_conflict")
        return Fact(next(iter(players))) if players else Fact(None, "server_player_unknown")

    @property
    def player_id(self) -> str | None:
        return self.player.value

    @property
    def outcome(self) -> ServeOutcome:
        result = self.result.value
        if result is None:
            return ServeOutcome(None, "unavailable", None, self.result.missing_reason)
        if self.annotated_let_event_ids:
            return ServeOutcome("let", "confirmed", ANNOTATED_SERVICE_LET)
        attempt = self.attempt
        assert attempt is not None
        manual = attempt["source_kind"] == "manual_confirmed"
        if result == "let":
            return ServeOutcome(result, "confirmed" if manual else "reference", attempt["source_kind"])
        if self.shot is not None and self.shot.landing_route == ConfirmationRoute.ESTIMATED_REPLY:
            return ServeOutcome(result, "reference", ConfirmationRoute.ESTIMATED_REPLY.value)
        route = serve_outcome_route(attempt)
        dependent = route in CONFIRMATION_POLICIES["serve.first_in_rate"].outcome_dependent
        return ServeOutcome(
            result, "confirmed" if manual else "reference", route.value,
            OUTCOME_DEPENDENT_CONFIRMATION if dependent else None,
        )


def _sequence_score(point: CanonicalPoint, reading: StatisticsReading | None) -> ServeScore:
    """Use the sequence's own score only for the serve conditions that request it."""
    assert point.sequence is not None and point.id is not None
    values: Row = {}
    estimates = {}
    for name, kind in (
        ("server_team", FactKind.POINT_SERVER_TEAM), ("winner_team", FactKind.POINT_WINNER),
        ("score_before", FactKind.SCORE_BEFORE),
    ):
        value = point.sequence["facts"][name]["confirmed"]
        if name in point.path_inputs:
            estimates[name] = point.path_inputs[name]
            values[name] = estimates[name].value
            continue
        table, row_id = "match_sequence_points", point.sequence["id"]
        source_field = f"facts/{name}/confirmed"
        if value is None and point.selected is None and reading is not None:
            record = reading.fact(kind, "points", point.id)
            if record is not None and record.prediction is not None:
                source = record.prediction.source
                table, row_id, source_field = source.table, source.row_id, source.field
                value = record.prediction.value
        if value is not None:
            estimates[name] = EstimatedInput(
                table, row_id, source_field, "human_score_not_confirmed", "use_match_sequence_score", value,
            )
        values[name] = value
    before = values["score_before"]
    return ServeScore(
        values["server_team"], values["winner_team"],
        count_from_dict(before) if before is not None else None,
        estimates=estimates,
        hold=None if estimates else "human_score_not_confirmed",
    )


def _score(point: CanonicalPoint | None, ingest: Row, data: StatisticsInput) -> ServeScore:
    if point is None:
        return ServeScore(hold="point_assignment_unknown")
    if point.reason is not None:
        return ServeScore(hold=point.reason)
    confirmed = [
        view.row for view in point.local
        if view.confirmed_outcome and view.row.get("score_source") == "projects_json"
    ]
    if not confirmed:
        if (
            data.best_estimate and point.sequence is not None and point.score_hold_reason is None
            and all(view.row.get("score_source") == MATCH_SEQUENCE_SOURCE for view in point.local)
        ):
            return _sequence_score(point, data.reading)
        return ServeScore(hold=point.score_hold_reason or "human_score_not_confirmed")
    server: Side | None = only_known(row["server_team"] for row in confirmed)
    winner: Side | None = only_known(row["winner_team"] for row in confirmed)
    before = only_known(
        count_from_dict(row["score_before_json"])
        for row in confirmed if row["score_before_json"] is not None
    )
    bindings = [row.get("evidence_json", {}).get(SEQUENCE_BINDING, {}) for row in confirmed]
    sha = only_known(binding.get("projects_sha256") for binding in bindings)
    if not any(bindings):
        sha = ingest.get("projects_json_sha256")
    return ServeScore(
        server, winner, before, sha,
        tuple(sorted({binding["label_id"] for binding in bindings if "label_id" in binding})),
    )


def _score_side(score: ServeScore, rules: ScoringRules | None) -> Fact[ServeSide]:
    if score.hold is not None:
        return Fact(None, score.hold)
    if score.server is None:
        return Fact(None, "server_team_unconfirmed")
    if score.before is None:
        return Fact(None, "score_before_unconfirmed")
    if rules is None:
        return Fact(None, "scoring_rules_unavailable")
    if game_rule(rules, score.before).margin == 1 and score.before.points == (3, 3):
        return Fact(None, "no_ad_service_court_choice_unrecorded")
    return Fact("ad" if sum(score.before.points) % 2 else "deuce")


def _contact_side(geometry: Row | None, end: CourtEnd | None, *, recovered: bool = False) -> Fact[ServeSide]:
    if geometry is None:
        return Fact(None, "shot_geometry_missing")
    x = geometry.get("contact_x_m")
    if x is None:
        return Fact(None, "contact_x_missing")
    if end is None:
        return Fact(None, "server_end_unresolved")
    quality = geometry["quality_json"]
    if geometry.get("definition_version") == DEFINITION_VERSION:
        if not recovered and quality.get("contact", {}).get("position_source_kind") != "observed":
            return Fact(None, "serve_contact_fit_not_observed")
    elif not quality.get("contact_window_fully_observed"):
        return Fact(None, "serve_contact_window_incomplete")
    if "contact_x_side" not in quality:
        return Fact(None, "serve_contact_window_side_not_generated")
    side = quality["contact_x_side"]
    if type(side) is not int or side not in (-1, 0, 1):
        raise ValueError("Invalid S4 contact X side")
    if side == 0:
        return Fact(None, "serve_contact_window_side_ambiguous")
    return Fact("deuce" if side == 1 else "ad")


def _reconciled_side(
    expected: Fact[ServeSide], measured: Fact[ServeSide], hold: str | None,
) -> Fact[ServeSide]:
    if reason := hold or expected.missing_reason or measured.missing_reason:
        return Fact(None, reason)
    if expected.value != measured.value:
        return Fact(None, "score_contact_side_conflict")
    return expected


def _course(
    geometry: Row | None, end: CourtEnd | None, side: Fact[ServeSide],
    profile: CourtNetProfile | None, *, representative: bool = False, best_estimate: bool = False,
    recovered: bool = False,
    adopted_bounce: tuple[float, float] | None = None,
) -> Fact[ServeCourse]:
    if side.value is None:
        return Fact(None, side.missing_reason)
    assert geometry is not None
    if end is None:
        return Fact(None, "server_end_unresolved")
    if profile is None:
        return Fact(None, "court_profile_missing")
    if adopted_bounce is not None:
        x, y = adopted_bounce
    else:
        if geometry["landing_source_kind"] is None:
            return Fact(None, geometry["landing_missing_reason"])
        if not representative and not recovered and geometry["landing_source_kind"] != "observed":
            return Fact(None, "serve_landing_estimated")
        x, y = geometry.get("first_bounce_x_m"), geometry.get("first_bounce_y_m")
        if x is None or y is None:
            return Fact(None, "serve_landing_coordinates_missing")
    across_box = end * x if side.value == "deuce" else -end * x
    third = profile.singles_width_m / 6
    edges = (third, 2 * third)

    def estimate(reason: str, rule: str) -> Fact[ServeCourse]:
        if not best_estimate:
            return Fact(None, reason)
        assert geometry is not None
        value = SERVE_COURSE_VALUES[bisect_right(edges, max(0.0, across_box))]
        return Fact(value, estimates=(geometry_input(geometry, "serve_course", reason, rule, value),))

    if recovered or adopted_bounce is not None:
        if end * y >= 0 or across_box < -profile.ball_radius_m:
            return estimate("serve_landing_outside_diagonal_half", "project_to_diagonal_half")
        return Fact(SERVE_COURSE_VALUES[bisect_right(edges, across_box)])
    if geometry.get("definition_version") == DEFINITION_VERSION:
        fit = geometry["quality_json"].get("first_bounce_evidence", {}).get("fit") or {}
        error = fit.get("error_xyz_m")
        if not isinstance(error, list) or len(error) != 3 or not all(
            type(value) in (int, float) and isfinite(value) and value >= 0 for value in error
        ):
            return Fact(None, "serve_landing_fit_uncertainty_missing")
        dx, dy, _ = error
        if end * y >= 0 or across_box < -profile.ball_radius_m:
            return estimate("serve_landing_outside_diagonal_half", "project_to_diagonal_half")
        if end * y + dy >= 0 or across_box - dx < -profile.ball_radius_m:
            return Fact(None, "serve_landing_diagonal_half_uncertain")
        if bisect_right(edges, across_box - dx) != bisect_right(edges, across_box + dx):
            return estimate("serve_landing_course_boundary_spanned", "use_center_course")
    else:
        if not representative and not geometry["quality_json"].get("landing_window_fully_observed"):
            return Fact(None, "serve_landing_window_incomplete")
        if end * y >= 0 or across_box < -profile.ball_radius_m:
            return estimate("serve_landing_outside_diagonal_half", "project_to_diagonal_half")
    return Fact(SERVE_COURSE_VALUES[bisect_right(edges, across_box)])


def _speed(geometry: Row | None) -> Fact[float]:
    if geometry is None:
        return Fact(None, "shot_geometry_missing")
    speed = geometry.get("outgoing_speed_mps")
    if speed is None:
        return Fact(None, "outgoing_speed_unavailable")
    if not isfinite(speed) or speed < 0:
        raise ValueError("Invalid persisted outgoing serve speed")
    return Fact(float(speed) * 3.6)


def _point_outcome(score: ServeScore, hold: str | None) -> Fact[ServePointOutcome]:
    if reason := hold or score.hold:
        return Fact(None, reason)
    if score.server is None:
        return Fact(None, "server_team_unconfirmed")
    if score.winner is None:
        return Fact(None, "human_winner_not_confirmed")
    return Fact("won" if score.server == score.winner else "lost")


def _attempt_number(
    attempt: Row | None, hold: str | None, conflicts: tuple[str, ...],
) -> tuple[Fact[ServeNumber], str | None, str | None]:
    if attempt is None:
        return Fact(None, hold or "serve_attempt_missing"), None, None
    evidence = attempt["evidence_json"]
    gt = evidence.get("outcome_gt")
    numbered_attempt = (
        {**attempt, **evidence["s3_observation"]}
        if gt is not None and not gt["numbered"] else attempt
    )
    basis, restriction = serve_number_evidence(numbered_attempt)
    number_hold = hold or (SERVE_GT_CONFLICT if "serve_number" in conflicts else restriction)
    # Result-dependent numbering is descriptive here. It never selects the
    # denominator of a first-/second-serve result rate.
    if number_hold == NUMBER_DEPENDS_ON_RESULT:
        number_hold = None
    number: Fact[ServeNumber] = (
        Fact(None, number_hold)
        if number_hold else Fact(cast(ServeNumber, attempt["serve_number"]))
    )
    return number, basis, restriction


def _attempt_result(
    attempt: Row | None, hold: str | None, let_events: tuple[int, ...],
) -> tuple[Fact[ServeResult], tuple[int, ...]]:
    if hold is not None:
        return Fact(None, hold), ()
    if attempt is not None and attempt["result"] != "unknown":
        return Fact(cast(ServeResult, attempt["result"])), ()
    evidence = attempt["evidence_json"] if attempt is not None else {}
    # A certain annotation can fill a missing result. Preserve any result
    # dispute already recorded by S3.
    if let_events and "result" not in evidence.get("overlapping_conflicts", ()):
        return Fact("let"), let_events
    missing = "serve_attempt_missing" if attempt is None else "serve_result_unresolved"
    return Fact(None, evidence.get("result_reason") or missing), ()


def _serve(
    point: CanonicalPoint | None, shot: Contact | None, attempts: tuple[Row, ...],
    score: ServeScore, rules: ScoringRules | None, profiles: dict[int, CourtNetProfile],
    geometry_by_event: dict[int, Row], reading: StatisticsReading | None, *, best_estimate: bool,
) -> Serve:
    attempt = attempts[0] if len(attempts) == 1 else None
    conflicts: tuple[str, ...] = ()
    if attempt is not None:
        evidence = attempt["evidence_json"].copy()
        if conflict := evidence.pop("outcome_gt_conflict", None):
            conflicts = tuple(conflict["fields"])
            # The descriptive analysis can use agreed attempt fields even
            # when a rate holds the entire attempt after a GT conflict.
            attempt = {**attempt, "evidence_json": evidence}
    context_hold = (
        "overlapping_serve_attempts_conflict" if len(attempts) > 1
        else serve_context_hold(attempt) if attempt is not None else None
    )
    views = tuple(
        view for view in shot.views
        if statistically_eligible(view.event)
        and (view.excluded is None or view.excluded == "service_let")
    ) if shot else ()
    certain = tuple(
        view for view in views
        if view.event["status"] == "certain" and view.event.get("estimated_from_status") != "uncertain"
    )
    subtype = only_known(view.event["subtype"] for view in certain)
    shot_hold = (
        "overlapping_contact_conflict" if shot and shot.identity_conflict
        else (shot.exclusion or "serve_contact_uncertain") if shot and not certain else None
    )
    serve_type: Fact[ServeType] = (
        Fact(cast(ServeType, subtype))
        if subtype in SERVE_TYPE_VALUES and not shot_hold
        else Fact(None, shot_hold or "serve_type_unavailable")
    )
    hold = context_hold or shot_hold
    number, basis, restriction = _attempt_number(attempt, hold, conflicts)
    geometry = shot.geometry if shot is not None else None
    ends = {
        view.id: cast(CourtEnd, view.event["court_side"])
        for view in certain if view.event["court_side"] in (-1, 1)
    }
    end = ends.get(geometry["ball_event_id"]) if geometry is not None else None
    landing_row = shot.landing_geometry if shot is not None else None
    landing_end = ends.get(landing_row["ball_event_id"]) if landing_row is not None else None
    profile_id = landing_row.get("profile_id") if landing_row is not None else None
    profile = profiles.get(profile_id) if profile_id is not None else None
    expected = _score_side(score, rules)
    inputs = shot.geometry_inputs if shot else {}
    measured = _contact_side(geometry, end, recovered="contact" in inputs)
    # Keep the representative geometry for the measurements and compare every
    # certain view's side before using it as a condition.
    observed_sides = {measured.value} | {
        _contact_side(geometry_by_event.get(view.id), ends.get(view.id)).value
        for view in certain if geometry is None or view.id != geometry["ball_event_id"]
    }
    if len(observed_sides - {None}) > 1:
        measured = Fact(None, "overlapping_serve_contact_side_conflict")
    let_events = (
        tuple(sorted({
            event_id
            for view in certain if view.excluded == "service_let" and view.immediate == "let"
            for event_id in view.evidence_event_ids
        }))
        if shot is not None and shot.immediate == "let" else ()
    )
    result, let_events = _attempt_result(
        attempt, hold or (SERVE_GT_CONFLICT if "result" in conflicts else None), let_events,
    )
    side = _reconciled_side(expected, measured, hold)
    adopted_bounce = only_known(
        view.adopted_bounce_xy for view in certain
        if landing_row is not None and view.id == landing_row["ball_event_id"]
    )
    disputed = shot is not None and shot.landing_route == ConfirmationRoute.ESTIMATED_REPLY
    course = (
        Fact[ServeCourse](None, GEOMETRY_OUTCOME_CONFLICT) if disputed
        else _course(
            landing_row, landing_end, side, profile, best_estimate=best_estimate,
            recovered="landing" in inputs, adopted_bounce=adopted_bounce,
        )
    )
    landing = (
        practical_landing(shot, reading)
        if shot is not None and attempt is not None and not conflicts and result.value != "let"
        and hold is None else None
    )
    if number.value is None and (
        result.value is None or (attempt is not None and attempt.get("practical_result_sources"))
    ):
        landing = None
    if landing is not None and result.value is not None and (result.value == "in") != (landing.result == "in"):
        landing = None
    practical_course = course if disputed or adopted_bounce is not None else (
        _course(landing_row, landing_end, side, profile, representative=True)
        if landing is not None else Fact[ServeCourse](None, "practical_serve_landing_unresolved")
    )
    course_sources = landing.sources if landing is not None and practical_course.value is not None else ()
    if course.value is not None and course.value == practical_course.value and (
        result.value in ("in", "fault") and course_sources == ("observed_landing",)
    ):
        course_sources = ()
    speed = _speed(geometry)
    speed_sources: tuple[PracticalSource, ...] = ()
    if reading is not None and reading.practical and geometry is not None:
        speed_fact = reading.admission(FactKind.OUTGOING_SPEED, "shot_geometry_features", geometry["id"])
        speed = Fact(float(speed_fact.value) * 3.6) if speed_fact is not None else Fact(None, "outgoing_speed_unavailable")
        speed_sources = practical_sources(speed_fact) if speed_fact is not None else ()
    return Serve(
        point, shot, attempts, conflicts, score, expected.value, measured.value, end, side,
        number, basis, restriction, serve_type, result, let_events, _point_outcome(score, context_hold),
        course, practical_course, course_sources, speed, speed_sources,
    )


def _point_serves(
    point: CanonicalPoint, geometry_by_event: dict[int, Row],
) -> Iterator[tuple[Contact | None, tuple[Row, ...]]]:
    attempts = {attempt["id"]: attempt for attempt in point.attempts}
    by_event = {attempt["ball_event_id"]: key for key, attempt in attempts.items()}
    matched = set()
    for shot in point.shots:
        linked = sorted({attempt["id"] for attempt in shot.attempts} | {
            by_event[view.id] for view in shot.views if view.id in by_event
        })
        if not linked and not _observed_serve(shot):
            continue
        if (
            shot.geometry is None and shot.exclusion == "service_let"
            and (let_geometry := next((
                geometry_by_event[view.id] for view in shot.views if view.id in geometry_by_event
            ), None)) is not None
        ):
            shot = replace(shot, geometry=let_geometry, geometry_ids=(let_geometry["id"],))
        yield shot, tuple(attempts[key] for key in linked)
        matched.update(linked)
    for key in sorted(attempts.keys() - matched):
        yield None, (attempts[key],)


def _observed_serve(shot: Contact) -> bool:
    return any(
        view.event["subtype"] in SERVE_TYPE_VALUES and statistically_eligible(view.event)
        for view in shot.views
    )


def observe_serves(tables: Tables, data: StatisticsInput) -> Iterable[Serve]:
    """Share observational rows between saved metrics and the match API."""
    rules = match_scoring_rules(tables["match_contexts"][0])
    ingests = tables.get("ingest_runs", ())
    ingest = ingests[0] if ingests else {}
    profiles = {
        row["id"]: CourtNetProfile.from_record(row) for row in tables.get("court_net_profiles", ())
    }
    geometry_by_event = shot_geometry_by_event(tables)
    for point in data.points:
        score = _score(point, ingest, data)
        for shot, attempts in _point_serves(point, geometry_by_event):
            yield _serve(point, shot, attempts, score, rules, profiles, geometry_by_event, data.reading,
                         best_estimate=data.best_estimate)
    for group in data.orphan_shot_groups:
        score = _score(None, ingest, data)
        for shot in group.shots:
            if _observed_serve(shot):
                yield _serve(None, shot, (), score, rules, profiles, geometry_by_event, data.reading,
                             best_estimate=data.best_estimate)
