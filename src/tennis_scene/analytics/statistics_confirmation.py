"""Confirmation routes and eligibility for the confirmed-observation metrics."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType

from src.tennis_scene.analytics.positioning_contract import POSITION_METRIC
from src.tennis_scene.analytics.serve_conditions import SERVE_METRIC_AXES
from src.tennis_scene.analytics.shot_analysis import (
    SHOT_MEASUREMENT_UNITS,
    SHOT_MISS_RESULTS,
)


class ConfirmationRoute(StrEnum):
    SCORE = "confirmed_score"
    SCORE_OPPORTUNITY = "confirmed_pre_point_score"
    GAME_LEDGER = "confirmed_game_ledger"
    AUTO_SCORE_OPPORTUNITY = "auto_pre_point_score"
    AUTO_GAME_LEDGER = "auto_game_ledger"
    CONTACT = "confirmed_contact"
    SUBTYPE = "annotated_subtype"
    PREDICTED_CONTACT = "predicted_contact"
    PREDICTED_SUBTYPE = "predicted_subtype"
    WIN_WITH_CONTACT = "confirmed_score_and_contact_condition"
    WIN_WITH_LANDING = "confirmed_score_and_observed_landing_condition"
    POSITION_ZONE = "confirmed_score_and_resolved_position_zone"
    REVIEWED_ASSESSMENT = "reviewed_error_assessment"
    RESOLVED_SEQUENCE = "resolved_contact_sequence"
    CONFIRMED_COUNT = "confirmed_observations_for_count"
    REVIEWED_TERMINAL = "reviewed_terminal_cause"
    REVIEWED_SERVE = "reviewed_serve_outcome"
    REVIEWED_LINE = "reviewed_line_call"
    COVERED_SERVICE_POINT = "reviewed_legal_serve_and_covered_point"
    SECOND_OPPORTUNITY = "second_serve_established_before_point_result"
    CONTINUED_PLAY = "continued_play"
    TERMINAL_WIN_IMPLIES_IN = "reviewed_unreturned_implies_in"
    NET_STOP = "annotated_net_stop"
    NET_SERVE_FAULT = "annotated_serve_net_fault"
    NET_DOUBLE_FAULT = "annotated_double_fault"
    SERVE_BY_RETURN = "serve_legality_established_by_return"
    OTHER_DERIVED_SERVE = "other_derived_serve_outcome"
    REVIEWED_DF = "reviewed_double_fault_from_attempts"
    RETURN_SEEN = "receiver_contact_rules_out_ace"
    RECEIVER_WON = "receiver_win_rules_out_ace"
    DF_RULES_OUT_ACE = "double_fault_rules_out_ace"
    OWN_FAULT_NUMBERING = "first_serve_number_established_by_its_fault"
    GT_TERMINAL = "outcome_gt_terminal_cause"
    GT_SERVE_RETURN = "outcome_gt_serve_by_return"
    GT_SERVE_ACE = "outcome_gt_serve_by_ace"
    GT_SERVE_NET_FAULT = "outcome_gt_serve_net_fault"
    GT_SERVE_VISUAL = "outcome_gt_visual_serve_result"
    GEOMETRY_LINE_CALL = "geometry_line_call_candidate"
    ESTIMATED_SHOT_FAILURE = "estimated_shot_failure"
    REVIEWED_OUT_SUBTYPE = "prefer_reviewed_out_subtype"
    ESTIMATED_REPLY = "estimated_opponent_reply"
    GEOMETRY_LANDING_MISSING = "geometry_landing_missing"
    GEOMETRY_MEASUREMENT = "shot_geometry_measurement"
    RULE_SEGMENT = "point_rule_segment"
    RULE_WINNER = "point_rule_winner"
    RULE_TERMINAL = "point_rule_terminal_cause"
    RULE_SERVE = "point_rule_serve_outcome"


@dataclass(frozen=True)
class ConfirmationPolicy:
    population: str
    independent: Mapping[ConfirmationRoute, str]
    outcome_dependent: Mapping[ConfirmationRoute, str] = field(default_factory=dict)
    fixed_route: ConfirmationRoute | None = None

    def choose(
        self, routes: Iterable[ConfirmationRoute | None]
    ) -> ConfirmationRoute | None:
        known = {route for route in routes if route is not None}
        return next(
            (route for route in self.independent if route in known),
            next((route for route in self.outcome_dependent if route in known), None),
        )


R = ConfirmationRoute

SEQUENCE_SERVICE_RATE_ROUTES: Mapping[str, ConfirmationRoute] = MappingProxyType(
    {
        "serve.point_win_rate": R.RULE_WINNER,
        "return.point_win_rate": R.RULE_WINNER,
        "serve.first_in_rate": R.RULE_SERVE,
        "serve.first_point_win_rate": R.RULE_WINNER,
        "serve.second_point_win_rate": R.RULE_WINNER,
    }
)


def _fixed(
    population: str, route: ConfirmationRoute, rationale: str
) -> ConfirmationPolicy:
    return ConfirmationPolicy(population, {route: rationale}, fixed_route=route)


_SCORE_WIN = "The confirmed score ledger records wins and losses under the same rule."
_RULE_WIN = "A rule winner requires decisive terminal evidence. A net stop, an unreturned ball and a second fault require different observations and resolve at different rates."
_RULE_TERMINAL_COUNT = {
    R.RULE_TERMINAL: "This counts observed rule classifications and reports their unresolved population separately.",
}
_RULE_TERMINAL_SHOT = {
    R.RULE_TERMINAL: "The point state machine adjudicates only the point's ending contact, not earlier contacts that stayed in play.",
}


def _scored(
    population: str, rationale: str, route: ConfirmationRoute = R.SCORE,
) -> ConfirmationPolicy:
    """Use the independent score ledger for scalar win rates."""
    return ConfirmationPolicy(
        population,
        {route: rationale},
        {R.RULE_WINNER: _RULE_WIN},
        fixed_route=route,
    )


_GAME = ConfirmationPolicy(
    "completed_regular_games_in_the_subject_role",
    {
        R.GAME_LEDGER: "The complete game ledger establishes either winner, and the role is assigned before play.",
    },
    {
        R.AUTO_GAME_LEDGER: "Rule winners determine whether and when a game closes. Their outcome-dependent availability affects the games that appear in the ledger, including singleton candidates.",
    },
    fixed_route=R.GAME_LEDGER,
)
_OPPORTUNITY = ConfirmationPolicy(
    "played_opportunities_for_the_subject",
    {
        R.SCORE_OPPORTUNITY: "Confirmed scores before the point define the opportunity, independently of the point winner.",
    },
    {
        R.AUTO_SCORE_OPPORTUNITY: "The pre-point opportunity and its result depend on the availability of rule winners in the score sequence. A singleton candidate does not establish independent eligibility.",
    },
    fixed_route=R.SCORE_OPPORTUNITY,
)
_ASSESSMENT = _fixed(
    "subject_losses_with_reviewed_error_assessment",
    R.REVIEWED_ASSESSMENT,
    "The review can assign either forced or unforced. The raw count covers reviewed losses.",
)
_RALLY = _fixed(
    "points_with_resolved_rally_length",
    R.RESOLVED_SEQUENCE,
    "The raw count covers resolved sequences, including a confirmed double fault as zero.",
)
_SERVE_RESULT = {
    R.REVIEWED_SERVE: "The same attempt review can call either in or fault.",
}
_GEOMETRY_SERVE_RESULT = (
    "S4 applies the diagonal service box to either landing result on a serve "
    "numbered independently of its own outcome."
)
_GEOMETRY_SHOT_RESULT = (
    "S4 applies the same line test to both legal and out observed landings, "
    "including earlier contacts as well as deciding contacts."
)
_MISSING_S4_LANDING = {
    R.GEOMETRY_LANDING_MISSING: "An otherwise eligible contact can fail before it lands. Missing landing coverage can also hide that failure, so either outcome remains possible.",
}
GT_SERVE_ROUTE_REASONS: Mapping[ConfirmationRoute, str] = MappingProxyType(
    {
        R.GT_SERVE_RETURN: "The v1 GT assigns in when an opponent returns the serve after a bounce.",
        R.GT_SERVE_ACE: "The v1 GT can infer a legal serve from the visually confirmed ace outcome.",
        R.GT_SERVE_NET_FAULT: "A GT observation selected for a visible net fault identifies only one kind of serve failure.",
        R.GT_SERVE_VISUAL: "The v1 GT's visual overrides are selected observations of individual outcomes. The protocol does not record a two-sided review of all attempts.",
    }
)
_ONE_SIDED_SERVES = {
    R.SERVE_BY_RETURN: "A receiver contact can establish in only and selects against no-contact serves.",
    R.NET_SERVE_FAULT: "The net event identifies only one kind of fault.",
    R.OTHER_DERIVED_SERVE: "No two-sided confirmation is recorded for this derived attempt result.",
    R.OWN_FAULT_NUMBERING: "The first serve is numbered because that very attempt faulted.",
    R.RULE_SERVE: "An in call requires an observed landing. Net faults and lets use different contacts, so their probability of being resolved differs.",
    **GT_SERVE_ROUTE_REASONS,
}
_DEPENDENT_SERVE_WINS = {**_ONE_SIDED_SERVES, R.RULE_WINNER: _RULE_WIN}
_RAW_SERVICE_COUNT = {
    R.CONFIRMED_COUNT: "Count the resolved observations and retain their coverage.",
    **_RULE_TERMINAL_COUNT,
    R.RULE_SERVE: "Count the status resolved from the rule serve call and report holds separately.",
}
_REVIEWED_TERMINATION = {
    R.REVIEWED_TERMINAL: "Explicit terminal review allows either a successful terminal shot or a failure, and all terminal categories.",
}
_ONE_SIDED_SHOTS = {
    R.CONTINUED_PLAY: "A subsequent in-point contact establishes the earlier shot's success only.",
    R.NET_STOP: "The annotation establishes only net failures.",
    R.GT_TERMINAL: "The outcome GT labels only the deciding contact, so a shot gets a GT result because the point ended there.",
}
_GT_POINT_REVIEW = "The outcome GT reviews every point and can assign any terminal cause, so the point-level status does not select the result."

_ESTIMATED_SHOTS = {
    R.ESTIMATED_SHOT_FAILURE: "Best estimates count net stops and own-court bounces as failed shots.",
    R.ESTIMATED_REPLY: "Best estimates prefer an opposing reply to a conflicting geometric out call.",
}
_SHOT_ANALYSIS_OUTCOME = ConfirmationPolicy(
    "nonserve_contacts_in_the_selected_stroke_or_zone_with_adjudicated_outcomes",
    {**_REVIEWED_TERMINATION, **_ESTIMATED_SHOTS, R.GEOMETRY_LINE_CALL: _GEOMETRY_SHOT_RESULT,
     R.REVIEWED_OUT_SUBTYPE: "S4 establishes an out. A human review supplies only the disputed subtype."},
    {**_ONE_SIDED_SHOTS, **_RULE_TERMINAL_SHOT, **_MISSING_S4_LANDING},
)
_SHOT_MEASUREMENT = _fixed(
    "nonserve_contacts_in_the_selected_stroke_or_zone_with_the_selected_measurement",
    R.GEOMETRY_MEASUREMENT,
    "The same measurement rule is used for every selected contact regardless of its immediate result.",
)
_SERVE_ANALYSIS = _fixed(
    "observed_serve_attempts_in_the_selected_side_and_reviewed_point_outcome",
    R.WIN_WITH_CONTACT,
    "The score ledger supplies either outcome. The same contact-side and observation rules apply to all attempts.",
)

# Each metric's population, available routes and symmetry judgment are defined here.
CONFIRMATION_POLICIES: Mapping[str, ConfirmationPolicy] = MappingProxyType(
    {
        "point.played_count": ConfirmationPolicy(
            "score_confirmed_or_rule_segmented_points",
            {
                R.SCORE: "This counts valid scored points for either winner.",
                R.RULE_SEGMENT: "A point segment counts whether or not the state machine decides its winner.",
            },
            fixed_route=R.SCORE,
        ),
        "point.win_rate": _scored("subject_points", _SCORE_WIN),
        "serve.point_win_rate": _scored(
            "subject_service_points",
            "Service role is established before the point and the ledger records either winner.",
        ),
        "serve.first_in_rate": ConfirmationPolicy(
            "subject_points_with_independently_numbered_first_serves",
            {**_SERVE_RESULT, R.GEOMETRY_LINE_CALL: _GEOMETRY_SERVE_RESULT},
            {**_ONE_SIDED_SERVES, **_MISSING_S4_LANDING},
        ),
        "serve.first_point_win_rate": ConfirmationPolicy(
            "subject_points_started_by_an_independently_numbered_legal_first_serve",
            {**_SERVE_RESULT, R.GEOMETRY_LINE_CALL: _GEOMETRY_SERVE_RESULT},
            {**_DEPENDENT_SERVE_WINS, **_MISSING_S4_LANDING},
        ),
        "serve.second_point_win_rate": ConfirmationPolicy(
            "subject_points_with_a_confirmed_second_serve_opportunity",
            {
                R.SECOND_OPPORTUNITY: "A numbered second attempt establishes the opportunity before the point result.",
                **_SERVE_RESULT,
            },
            _DEPENDENT_SERVE_WINS,
        ),
        "serve.double_fault_count": ConfirmationPolicy(
            "subject_service_points_with_known_double_fault_status",
            _RAW_SERVICE_COUNT,
            fixed_route=R.CONFIRMED_COUNT,
        ),
        "serve.double_fault_rate": ConfirmationPolicy(
            "subject_service_points_with_adjudicated_double_fault_status",
            {**_REVIEWED_TERMINATION, R.GT_TERMINAL: _GT_POINT_REVIEW, **_SERVE_RESULT},
            {
                **_ONE_SIDED_SERVES,
                R.RULE_TERMINAL: "A double fault requires a resolved second-serve transition and fault, while other terminal causes can resolve on distinct evidence.",
                R.RULE_SERVE: "A rule in call can only rule out a double fault.",
                R.NET_STOP: "The separately detected non-serve net stop establishes only no double fault.",
                R.NET_DOUBLE_FAULT: "The labelled sequence selects observed net faults, not all double faults.",
            },
        ),
        "serve.ace_count": ConfirmationPolicy(
            "subject_service_points_with_known_ace_status",
            _RAW_SERVICE_COUNT,
            fixed_route=R.CONFIRMED_COUNT,
        ),
        "serve.ace_rate": ConfirmationPolicy(
            "subject_service_points_with_adjudicated_ace_status",
            {
                R.COVERED_SERVICE_POINT: "A reviewed legal serve and covered point end establish receiver contact or its absence using one window.",
                R.GT_TERMINAL: "The outcome GT reviews every point and distinguishes a serve ace from every other terminal cause.",
            },
            {
                **_ONE_SIDED_SERVES,
                R.RULE_TERMINAL: "A rule ace requires the legal serve and two observed bounces, while other endings can resolve without that evidence.",
                R.RULE_SERVE: "A serve call with an undecided ending can only rule out an ace through the receiver's win.",
                R.RETURN_SEEN: "Observed contact alone can only rule out an ace.",
                R.RECEIVER_WON: "Receiver victory alone can only rule out an ace.",
                R.DF_RULES_OUT_ACE: "Confirmation restricted to double faults only establishes non-aces.",
            },
        ),
        **dict.fromkeys(SERVE_METRIC_AXES, _SERVE_ANALYSIS),
        "return.point_win_rate": _scored(
            "subject_receive_points",
            "The pre-point receiving role is independent of which side the ledger records as winner.",
        ),
        "return.in_play_rate": ConfirmationPolicy(
            "independently_adjudicated_legal_serve_opportunities",
            _REVIEWED_TERMINATION,
            {
                **_ONE_SIDED_SHOTS,
                **_ONE_SIDED_SERVES,
                R.RULE_TERMINAL: "The point state machine records an unreturned serve but not a return that stayed in play.",
                R.RULE_SERVE: "A serve call alone does not adjudicate the return.",
            },
        ),
        "shot.count": _fixed(
            "eligible_attributed_contacts",
            R.CONTACT,
            "This counts contacts, regardless of their later result.",
        ),
        "shot.type_share": _fixed(
            "eligible_attributed_contacts_with_annotated_subtype",
            R.SUBTYPE,
            "The same subtype annotation vocabulary and certainty rule cover each selected subtype and the other types.",
        ),
        "shot.terminal_error_rate": ConfirmationPolicy(
            "subject_nonserve_contacts_with_adjudicated_outcomes",
            {**_REVIEWED_TERMINATION, **_ESTIMATED_SHOTS, R.GEOMETRY_LINE_CALL: _GEOMETRY_SHOT_RESULT},
            {**_ONE_SIDED_SHOTS, **_RULE_TERMINAL_SHOT, **_MISSING_S4_LANDING},
        ),
        **dict.fromkeys(SHOT_MISS_RESULTS, _SHOT_ANALYSIS_OUTCOME),
        **dict.fromkeys(SHOT_MEASUREMENT_UNITS, _SHOT_MEASUREMENT),
        "shot.unreturned_point_count": _fixed(
            "points_with_confirmed_unreturned_shot_evidence",
            R.CONFIRMED_COUNT,
            "This is the raw confirmed count of points, with no inference about the frequency of missed confirmations.",
        ),
        "rally.contact_count": _RALLY,
        "rally.completed_shot_count": _RALLY,
        "conditional.point_win_rate": _scored(
            "subject_points_with_a_contact_in_the_selected_bin",
            "The bin describes contact or preceding play. The confirmed score records either winner and unknown bin membership stays unknown.",
            R.WIN_WITH_CONTACT,
        ),
        "game.service_win_rate": _GAME,
        "game.return_win_rate": _GAME,
        "score.break_point_conversion_rate": _OPPORTUNITY,
        "score.break_point_saved_rate": _OPPORTUNITY,
        "score.game_point_conversion_rate": _OPPORTUNITY,
        "score.match_point_conversion_rate": _OPPORTUNITY,
        "point.terminal_cause_count": ConfirmationPolicy(
            "subject_losses_with_a_reviewed_or_rule_termination_classification",
            {**_REVIEWED_TERMINATION, R.GT_TERMINAL: _GT_POINT_REVIEW, **_RULE_TERMINAL_COUNT},
            {
                R.NET_STOP: "The annotation-only net route cannot classify other terminal causes.",
                R.NET_DOUBLE_FAULT: "The annotation-only fault sequence cannot classify other terminal causes.",
                R.REVIEWED_DF: "A reviewed second fault can supply the point's DF fact, but attempts alone cannot classify other terminal causes.",
            },
        ),
        "point.forced_error_count": _ASSESSMENT,
        "point.unforced_error_count": _ASSESSMENT,
        "conditional.shot_error_rate": ConfirmationPolicy(
            "subject_contacts_in_the_selected_role_and_bin_with_adjudicated_outcomes",
            {
                **_REVIEWED_TERMINATION, **_ESTIMATED_SHOTS, **_SERVE_RESULT,
                R.GEOMETRY_LINE_CALL: f"{_GEOMETRY_SHOT_RESULT} {_GEOMETRY_SERVE_RESULT}",
            },
            {**_ONE_SIDED_SHOTS, **_ONE_SIDED_SERVES, **_RULE_TERMINAL_SHOT, **_MISSING_S4_LANDING},
        ),
        "conditional.landing_out_rate": ConfirmationPolicy(
            "subject_observed_landings_in_the_selected_bin_with_adjudicated_line_calls",
            {
                R.REVIEWED_LINE: "A reviewed line decision can record in or any out subtype.",
                R.GEOMETRY_LINE_CALL: _GEOMETRY_SHOT_RESULT,
            },
            {
                R.CONTINUED_PLAY: "The next contact can confirm in only.",
                R.TERMINAL_WIN_IMPLIES_IN: "A reviewed unreturned result can imply in but supplies no line decision for out contacts.",
                R.GT_TERMINAL: "The outcome GT calls a rally landing only at the point's deciding contact, not for every shot.",
                **_ONE_SIDED_SERVES,
                R.RULE_SERVE: "Rule serve faults carry no line subtype, so this route supplies in only.",
                **_RULE_TERMINAL_SHOT,
            },
        ),
        "conditional.landing_geometry_out_rate": _fixed(
            "subject_observed_landings_in_the_selected_bin_with_a_decisive_geometry_call",
            R.GEOMETRY_LINE_CALL,
            "S4 applies one rule to every observed landing and can call in or any out subtype. The value is a candidate, not a confirmed line call. Uncertain calls stay unknown.",
        ),
        "conditional.landing_point_win_rate": _scored(
            "subject_points_with_a_landing_observed_in_the_selected_bin",
            "The observed landing is the conditioning event and the score independently records either winner. An actual net stop cannot land in the zone. An unobserved possible landing leaves membership unknown.",
            R.WIN_WITH_LANDING,
        ),
        POSITION_METRIC: _fixed(
            "reviewed_point_phase_positions_with_a_resolved_zone",
            R.POSITION_ZONE,
            "The score ledger establishes who won. The reconstructed position is a reference measurement.",
        ),
    }
)

OUTCOME_DEPENDENT_CONFIRMATION = "outcome_dependent_confirmation"
GEOMETRY_LANDING_MISSING = "geometry_landing_outcome_dependent_missing"
NUMBER_DEPENDS_ON_RESULT = "serve_number_depends_on_own_result"
SCORE_CANDIDATE_OUTCOMES = "score_candidate_outcomes"
OUTCOME_DEPENDENT_EXCLUSIONS = frozenset(
    (OUTCOME_DEPENDENT_CONFIRMATION, NUMBER_DEPENDS_ON_RESULT, GEOMETRY_LANDING_MISSING)
)

PREDICTED_CONTACT_POLICIES = MappingProxyType(
    {
        "shot.count": _fixed(
            "covered_clip_local_predicted_contacts_with_attribution",
            R.PREDICTED_CONTACT,
            "The selected producer detected a contact within its observation coverage.",
        ),
        "shot.type_share": _fixed(
            "covered_clip_local_predicted_contacts_with_attribution_and_subtype",
            R.PREDICTED_SUBTYPE,
            "The producer supplied a subtype for a covered clip-local contact.",
        ),
    }
)
