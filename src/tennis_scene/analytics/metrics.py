"""Metric definitions and output validation for the Phase 2 aggregators."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, fields
from math import isclose, isfinite
from types import MappingProxyType
from typing import Any, Literal, Self, TypeAlias, get_args

from src.tennis_scene.analytics.facts.metric_evidence import PracticalEstimate
from src.tennis_scene.analytics.positioning_contract import (
    POSITION_METRIC,
    ZONE_VERSION,
)
from src.tennis_scene.analytics.serve_conditions import (
    SERVE_ANALYSIS_VERSION,
    SERVE_BIN_VALUES,
    SERVE_COURSE_SHARE,
    SERVE_MEAN_SPEED,
    SERVE_METRIC_AXES,
    SERVE_TYPE_SHARE,
)
from src.tennis_scene.analytics.shot_analysis import (
    ANALYSIS_STROKES,
    CONTACT_ZONE_VERSION,
    CONTACT_ZONES,
    READABLE_CONTACT_ZONE_VERSIONS,
    SHOT_ANALYSIS_METRICS,
    SHOT_MISS_RESULTS,
)
from src.tennis_scene.analytics.statistics_confirmation import (
    OUTCOME_DEPENDENT_EXCLUSIONS,
    SCORE_CANDIDATE_OUTCOMES,
    SEQUENCE_SERVICE_RATE_ROUTES,
    ConfirmationRoute,
)

DEFINITION_VERSION = "1"

MetricStatus = Literal["complete", "partial", "unavailable"]
EstimateKind = Literal["exact", "reference", "bounds", "unavailable"]
ScoreRateOutcome = Literal["lost", "outside", "won"]
SubjectType = Literal["team", "pair", "player", "point"]
MetricUnit = Literal["point", "game", "serve_attempt", "shot_attempt", "player_position"]
CountRelation = Literal["exact_count", "subset_count", "ratio", "multi_per_unit", "mean"]
TerminalCause = Literal[
    "net_error",
    "out_long",
    "out_wide",
    "out_both",
    "double_fault",
    "unreturned",
    "other",
    "unknown",
]
TerminalCauseSource = Literal[
    "manual_confirmed", "derived_annotation_score", "point_rule", "match_sequence", "unknown"
]
# Source of facts decided by the automatic point state machine.
POINT_RULE_SOURCE = "point_rule"
ANNOTATED_SEQUENCE = "annotated_sequence"
REVIEWED_SEQUENCE = "reviewed_sequence"
MATCH_SEQUENCE_SOURCE: Literal["match_sequence"] = "match_sequence"
ErrorAssessment = Literal["forced", "unforced", "undetermined"]
SourceId: TypeAlias = int | str

TERMINAL_CAUSES_BY_SOURCE: Mapping[TerminalCauseSource, tuple[TerminalCause, ...]] = (
    MappingProxyType(
        {
            "manual_confirmed": tuple(
                cause for cause in get_args(TerminalCause) if cause != "unknown"
            ),
            "derived_annotation_score": ("net_error", "double_fault"),
            # The automatic point state machine can decide every terminal category.
            "point_rule": tuple(
                cause for cause in get_args(TerminalCause) if cause != "unknown"
            ),
            MATCH_SEQUENCE_SOURCE: tuple(
                cause for cause in get_args(TerminalCause) if cause != "unknown"
            ),
            "unknown": ("unknown",),
        }
    )
)


@dataclass(frozen=True)
class MatchPointId:
    """Identity shared by clip-level records of the same point in one match."""

    match_context_id: int
    match_point_key: str

    def __post_init__(self) -> None:
        if (
            type(self.match_context_id) is not int
            or self.match_context_id <= 0
            or not isinstance(self.match_point_key, str)
            or not self.match_point_key.strip()
        ):
            raise ValueError(
                "A canonical point requires a match ID and match point key"
            )


PointBinKey: TypeAlias = tuple[MatchPointId, SourceId, str]

_TEAM: tuple[SubjectType, ...] = ("team", "pair")
_PLAYER_TEAM: tuple[SubjectType, ...] = ("player", "team", "pair")
_SCORING_TEAM_PLAYER: tuple[SubjectType, ...] = ("team", "player")
_POINT: tuple[SubjectType, ...] = ("point",)
_SHOT_AXES = (
    "contact_height",
    "shot_subtype",
    "shot_role",
    "incoming_speed",
    "incoming_landing_depth",
    "contact_position",
    "hitter_movement",
)
_LANDING_AXES = ("landing_depth", "landing_lane", "landing_course")
_SHOT_ROLE_FILTERS = {
    "serve": ("serve",),
    "return": ("return",),
    "rally": ("rally",),
    "non_serve": ("return", "rally"),
}
_NON_SERVE_ERRORS = ("net_error", "out_long", "out_wide", "out_both")
_UNIT_ID_GROUPS: dict[MetricUnit, str] = {
    "point": "point_ids",
    "game": "game_ids",
    "serve_attempt": "serve_attempt_ids",
    "shot_attempt": "ball_event_ids",
    "player_position": "player_position_ids",
}
_MATCH_POINT_FIELDS = ["match_context_id", "match_point_key"]

_RULES: dict[str, dict[str, Any]] = {
    "availability": {
        "empty_denominator": {"value": None, "status": "unavailable"},
        "complete": "Evaluable candidates exist and none are unknown for this metric.",
        "partial": "Evaluable candidates and unknown candidates both exist.",
        "estimation": {
            "exact": "Value for the resolved observations under the metric definition.",
            "reference": "The same calculation on permitted estimated evidence such as contacts, identities, point outcomes or scores.",
            "bounds": "Bound the rate using the admissible outcomes for each uncertain unit. Other unknown and excluded observations stay outside the interval.",
            "unavailable": "There is no admissible scalar value or interval.",
        },
        "counts": "candidate_count = resolved_count + unknown_count + sum(excluded_by_reason.values())",
        "denominator": "resolved_count",
        "missing": "Determine eligibility and missing inputs per metric. A known point result can be used when shot features are missing.",
    },
    "detected_contacts": {
        "reference": "Count eligible predicted shot contacts attributed to the subject within the selected producer's clip coverage. Subtype shares use the contacts for which that producer supplies a subtype. Point membership and serve role remain unknown. Overlapping clips can count the same physical contact twice.",
    },
    "point": {
        "idempotency_key": _MATCH_POINT_FIELDS,
        "winner_score_status": "confirmed",
        "eligibility": "Use valid points with confirmed boundaries where the metric requires them. Keep truncated or multiple points unresolved when a required boundary is missing. Deduplicate overlapping clips by point identity.",
        "team_credit": "Credit the team once. Credit a player only in the role specified by the metric.",
    },
    "serve_attempts": {
        "valid_numbers": [1, 2],
        "unknown_number": None,
        "let_advances_serve_number": False,
        "let_in_first_in_denominator": False,
        "first_fault_requires_second_serve": True,
        "second_fault_terminal_cause": "double_fault",
        "double_fault_in_second_serve_win_denominator": True,
        "double_fault_in_return_win_denominator": True,
        "double_fault_in_return_in_play_denominator": False,
        "eligibility": "Identify attempts from confirmed context. A let replays the same serve number and its first bounce is outside the rally. A first observed shot can have an unknown serve number.",
    },
    "serve_analysis_condition": {
        "version": SERVE_ANALYSIS_VERSION,
        "eligibility": "Compare observed serve attempts by the server's score side and the human-confirmed point result. The pre-point score half must agree with the S4 verdict over the full ball X contact window. Hold the side when S4 verdicts disagree across overlapping clips. Each attempt in a point keeps its own observation and shares the point result. Hold attempts with unresolved results and exclude established service lets.",
        "point_winner_source": "projects_json",
        "serve_course": "Classify the observed first opponent-side bounce by the lateral thirds of the diagonal service box, from centre line to outside. The boundary belongs to the outer third and a wide fault on the same half can be wide.",
        "speed_unit": "km/h",
        "estimate": "reference",
    },
    "ace": {
        "requires": [
            "legal_serve",
            "confirmed_no_receiver_contact",
            "confirmed_point_win",
        ],
        "missing": "An absent next shot with truncation or tracking gaps leaves ace status unknown.",
    },
    "shot_attempts": {
        "excludes": ["dead_ball", "let_replay"],
        "serve_faults_in_shot_count": True,
        "eligibility": "Use in-point racket contacts with established serve, return or rally role. A known contact with unknown subtype can contribute to shot count and remains unknown for subtype share.",
    },
    "shot_error": {
        "denominator_unit": "shot_attempt",
        "serve_faults_in_nonserve_error_rate": False,
        "serve_faults_in_serve_bin": True,
        "eligibility": "Use a known immediate legal or failed result. Count a net or out loss only for the attributed terminal non-serve shot. For serve bins use known fault/in on actual numbered attempts, excluding lets.",
    },
    "shot_error_role": {
        "role_filter": "shot_role",
        "roles_by_filter": _SHOT_ROLE_FILTERS,
        "serve": {
            "resolved_outcomes": ("in", "fault"),
            "error_outcomes": ("fault",),
            "excluded_outcomes": ("let",),
        },
        "non_serve": {
            "resolved_outcomes": ("legal", *_NON_SERVE_ERRORS),
            "error_outcomes": _NON_SERVE_ERRORS,
        },
    },
    "shot_analysis_condition": {
        "bin_version": CONTACT_ZONE_VERSION,
        "stroke": ANALYSIS_STROKES,
        "zone": CONTACT_ZONES,
        "eligibility": "Use canonical non-serve contacts attributed to the scoring side. Stroke conditions exclude unclassified strokes and center volleys. Zone conditions hold unassigned zones and admit both of those strokes when the non-serve role is known.",
    },
    "shot_analysis_outcome": {
        "eligibility": "Classify immediate legal, net or long/wide/both out results. Use the same adjudicated population for the total and each error rate. A decisive observed S4 landing can supply a reference when the input policy authorizes geometry. Conflicts stay visible and outcome-dependent confirmations require bounds.",
    },
    "shot_analysis_measurement": {
        "eligibility": "Average one finite feature per eligible contact. Numerator and denominator both count measured contacts. The confirmation evidence records their sum and the cell cites their geometry rows.",
    },
    "rally_contact": {
        "starts_at": "last_legal_serve",
        "includes_terminal_error_contact": True,
        "confirmed_double_fault_count": 0,
        "excludes": ["earlier_serve_fault", "let_replay", "dead_ball"],
    },
    "rally_completed": {
        "starts_at": "last_legal_serve",
        "includes_terminal_error_contact": False,
        "confirmed_double_fault_count": 0,
        "excludes": ["earlier_serve_fault", "let_replay", "dead_ball"],
    },
    "score": {
        "requires": ["scoring_rules", "eligible_score_ledger"],
        "confirmed": "Require a complete game from the confirmed ledger.",
        "auto": "Use feasible transitions to identify possible opportunities and fully covered regular games. Vary the outcome-dependent units between wins and losses to bound rates within the accepted prefix.",
        "eligibility": "Evaluate actual played opportunities under the recorded rules. Separate regular games from tiebreaks or final games. Repeated break points after deuce count as separate played points.",
    },
    "conditional_points": {
        "idempotency_key": [*_MATCH_POINT_FIELDS, "subject_id", "bin_id"],
        "denominator_unit": "point",
        "additive_across_bins": False,
        "player_value": "The player's team's result in points containing the player's qualifying shot.",
    },
    "observed_landing": {
        "population": "shots_with_observed_landing",
        "landing_source_kind": "observed",
        "axes": list(_LANDING_AXES),
        "assume_landing_when_missing": False,
        "eligibility": "Keep missing landing reasons, such as net stop, volley interception, tracking gap and truncation. Preserve signed out distances and report coverage alongside observed-landing metrics.",
    },
    "geometry_line_call": {
        "source": "shot_geometry_features.landing_result",
        "estimate": "geometry_candidate",
        "decisive_results": ["in", *_NON_SERVE_ERRORS[1:]],
        "unknown_results": ["uncertain"],
        "confirmed_line_call": False,
        "eligibility": "Use the S4 first-landing call with the line margin of the observed bounce. Report this candidate separately from confirmed landing outcomes.",
    },
    "terminal_cause": {
        "idempotency_key": _MATCH_POINT_FIELDS,
        "causes_by_source": dict(TERMINAL_CAUSES_BY_SOURCE),
        "max_causes_per_point": 1,
        "double_fault_can_also_count_as_net_error": False,
        "eligibility": "Use confirmed or deterministic annotation-plus-score provenance. The physical cause of a second serve fault belongs to the serve attempt.",
    },
    "error_assessment": {
        "source": "manual_confirmed",
        "unassessed": "undetermined",
        "zero_when_entirely_unassessed": False,
        "eligibility": "Require manual forced/unforced assessment. Keep terminal cause independent of assessment.",
    },
    "position_zone": {
        "version": ZONE_VERSION,
        "unit": "one player at one annotated instant",
        "condition": ["phase", "outcome", "zone"],
        "winner_source": "projects_json",
        "eligibility": "Admit two player slots per side at each moment with the selected confirmed outcome. Resolve a slot only with a supported side and depth zone. Report unattributed rows separately in positioning coverage.",
    },
}


@dataclass(frozen=True)
class MetricDefinition:
    metric_id: str
    numerator: str
    denominator: str
    unit: MetricUnit
    subject_types: tuple[SubjectType, ...]
    count_relation: CountRelation = "ratio"
    rules: tuple[str, ...] = ()
    bin_axes: tuple[str, ...] = ()
    required_filters: tuple[str, ...] = ()
    definition_version: str = DEFINITION_VERSION

    @property
    def value_kind(self) -> Literal["count", "rate", "mean"]:
        if self.count_relation == "mean":
            return "mean"
        return "rate" if self.count_relation == "ratio" else "count"

    @property
    def evidence_keys(self) -> dict[str, str]:
        denominator_group = _UNIT_ID_GROUPS[self.unit]
        numerator_group = (
            "ball_event_ids"
            if self.count_relation == "multi_per_unit"
            else denominator_group
        )
        return {
            "numerator": f"numerator_{numerator_group}",
            "denominator": f"denominator_{denominator_group}",
        }

    def to_record(self) -> dict[str, Any]:
        record = asdict(self)
        record["value_kind"] = self.value_kind
        record["evidence_keys"] = self.evidence_keys
        record["rules"] = deepcopy(
            {rule_id: _RULES[rule_id] for rule_id in ("availability", *self.rules)}
        )
        return record


_DEFINITIONS = (
    MetricDefinition(
        POSITION_METRIC,
        "Player positions in the selected depth zone.",
        "Zone-resolved player slots for the phase, side and confirmed point result.",
        "player_position",
        _SCORING_TEAM_PLAYER,
        rules=("position_zone",),
        required_filters=("phase", "outcome", "zone"),
        definition_version="2",
    ),
    MetricDefinition(
        "point.played_count",
        "Valid points played by the team.",
        "Points with valid eligibility from scores or rule segmentation.",
        "point",
        _TEAM,
        count_relation="exact_count",
        rules=("point",),
        definition_version="2",
    ),
    MetricDefinition(
        "point.win_rate",
        "Valid points won by the team.",
        "Valid points with a known winner.",
        "point",
        _TEAM,
        rules=("point",),
        definition_version="2",
    ),
    MetricDefinition(
        "serve.point_win_rate",
        "Service points won.",
        "Service points with a known winner.",
        "point",
        _PLAYER_TEAM,
        rules=("point", "serve_attempts"),
        definition_version="2",
    ),
    MetricDefinition(
        "serve.first_in_rate",
        "Points started with a legal first serve.",
        "Points with an independently numbered first serve and a reviewed in/fault decision.",
        "point",
        _PLAYER_TEAM,
        rules=("point", "serve_attempts"),
        definition_version="5",
    ),
    MetricDefinition(
        "serve.first_point_win_rate",
        "Points won after a legal first serve.",
        "Points with an independently numbered and reviewed legal first serve, with known winners.",
        "point",
        _PLAYER_TEAM,
        rules=("point", "serve_attempts"),
        definition_version="5",
    ),
    MetricDefinition(
        "serve.second_point_win_rate",
        "Points won when a second serve was required.",
        "Points with a known winner and independently confirmed second-serve opportunity.",
        "point",
        _PLAYER_TEAM,
        rules=("point", "serve_attempts"),
        definition_version="5",
    ),
    MetricDefinition(
        "serve.double_fault_count",
        "Confirmed double faults.",
        "Service points with known double fault status.",
        "point",
        _PLAYER_TEAM,
        count_relation="subset_count",
        rules=("point", "serve_attempts"),
    ),
    MetricDefinition(
        "serve.double_fault_rate",
        "Confirmed double faults.",
        "Service points with double-fault status available from an independent confirmation route.",
        "point",
        _PLAYER_TEAM,
        rules=("point", "serve_attempts"),
        definition_version="4",
    ),
    MetricDefinition(
        "serve.ace_count",
        "Confirmed aces.",
        "Service points with known ace status.",
        "point",
        _PLAYER_TEAM,
        count_relation="subset_count",
        rules=("point", "ace"),
    ),
    MetricDefinition(
        "serve.ace_rate",
        "Confirmed aces.",
        "Service points with ace status established by a reviewed legal serve and covered point end.",
        "point",
        _PLAYER_TEAM,
        rules=("point", "ace"),
        definition_version="4",
    ),
    MetricDefinition(
        SERVE_TYPE_SHARE,
        "Serve attempts of the selected type.",
        "Observed serve attempts with a known type in the selected side and point-outcome group.",
        "serve_attempt",
        _SCORING_TEAM_PLAYER,
        rules=("serve_analysis_condition",),
        bin_axes=SERVE_METRIC_AXES[SERVE_TYPE_SHARE],
        definition_version="3",
    ),
    MetricDefinition(
        SERVE_COURSE_SHARE,
        "Serve attempts with a first landing in the selected course.",
        "Observed serve attempts with a known course in the selected side and point-outcome group.",
        "serve_attempt",
        _SCORING_TEAM_PLAYER,
        rules=("serve_analysis_condition",),
        bin_axes=SERVE_METRIC_AXES[SERVE_COURSE_SHARE],
        definition_version="3",
    ),
    MetricDefinition(
        SERVE_MEAN_SPEED,
        "Mean outgoing serve speed (km/h).",
        "Observed serve attempts with a measured outgoing speed in the selected side and point-outcome group.",
        "serve_attempt",
        _SCORING_TEAM_PLAYER,
        count_relation="mean",
        rules=("serve_analysis_condition",),
        bin_axes=SERVE_METRIC_AXES[SERVE_MEAN_SPEED],
        definition_version="3",
    ),
    MetricDefinition(
        "return.point_win_rate",
        "Points won by the return side, including opponent double faults.",
        "Return points with a known winner. Player attribution requires a known designated receiver.",
        "point",
        _PLAYER_TEAM,
        rules=("point", "serve_attempts"),
        definition_version="2",
    ),
    MetricDefinition(
        "return.in_play_rate",
        "Legal returns put in play.",
        "Independently adjudicated legal serve opportunities and return results, including adjudicated aces as failed returns.",
        "serve_attempt",
        _PLAYER_TEAM,
        rules=("serve_attempts", "ace"),
        definition_version="4",
    ),
    MetricDefinition(
        "shot.count",
        "Attributed in-point contacts or eligible detected contacts on the clip timeline.",
        "Eligible contacts with established shot attribution.",
        "shot_attempt",
        _PLAYER_TEAM,
        count_relation="exact_count",
        rules=("shot_attempts", "detected_contacts"),
        definition_version="3",
    ),
    MetricDefinition(
        "shot.type_share",
        "Contacts of the selected detailed shot subtype.",
        "Eligible contacts with a known subtype.",
        "shot_attempt",
        _PLAYER_TEAM,
        rules=("shot_attempts", "detected_contacts"),
        required_filters=("shot_subtype",),
        definition_version="3",
    ),
    MetricDefinition(
        "shot.terminal_error_rate",
        "Non-serve shots that immediately lost the point by net or out.",
        "Non-serve shots with independently adjudicated legal or failed outcomes.",
        "shot_attempt",
        _PLAYER_TEAM,
        rules=("shot_attempts", "shot_error"),
        definition_version="4",
    ),
    MetricDefinition(
        "shot.unreturned_point_count",
        "Points won by a legal shot with no legal return. Winner attribution additionally requires confirmed no contact.",
        "Points with a known unreturned outcome and attributed shot.",
        "point",
        _PLAYER_TEAM,
        count_relation="subset_count",
        rules=("point", "shot_attempts"),
    ),
    MetricDefinition(
        "rally.contact_count",
        "Racket contacts from the last legal serve through point end, including the terminal error contact.",
        "The point when its rally length can be resolved, including a confirmed double fault as zero contacts.",
        "point",
        _POINT,
        count_relation="multi_per_unit",
        rules=("rally_contact",),
    ),
    MetricDefinition(
        "rally.completed_shot_count",
        "Racket contacts from the last legal serve through point end, excluding the terminal error contact.",
        "The point when its rally length can be resolved, including a confirmed double fault as zero completed shots.",
        "point",
        _POINT,
        count_relation="multi_per_unit",
        rules=("rally_completed",),
    ),
    MetricDefinition(
        "conditional.point_win_rate",
        "Unique points won that contain a shot in the specified condition bins.",
        "Unique points containing a qualifying shot, with known winners.",
        "point",
        _PLAYER_TEAM,
        rules=("point", "conditional_points"),
        bin_axes=_SHOT_AXES,
        definition_version="2",
    ),
    MetricDefinition(
        "game.service_win_rate",
        "Regular service games won.",
        "Completed regular service games with a known server and winner. Player rates require the same identified server throughout the game.",
        "game",
        _PLAYER_TEAM,
        rules=("score",),
        definition_version="2",
    ),
    MetricDefinition(
        "game.return_win_rate",
        "Regular return games won.",
        "Completed regular return games with a known server and winner.",
        "game",
        _TEAM,
        rules=("score",),
        definition_version="2",
    ),
    MetricDefinition(
        "score.break_point_conversion_rate",
        "Points won by the return side when it could win the regular game with the next point.",
        "Played break-point opportunities with a known winner.",
        "point",
        _TEAM,
        rules=("point", "score"),
        definition_version="2",
    ),
    MetricDefinition(
        "score.break_point_saved_rate",
        "Points won by the service side when the return side could win the regular game with the next point.",
        "Played break-point opportunities with a known winner. Player rates require an identified server for the point.",
        "point",
        _PLAYER_TEAM,
        rules=("point", "score"),
        definition_version="2",
    ),
    MetricDefinition(
        "score.game_point_conversion_rate",
        "Points won when the team could win the game with the next point.",
        "Played game-point opportunities for the team with a known winner.",
        "point",
        _TEAM,
        rules=("point", "score"),
        definition_version="2",
    ),
    MetricDefinition(
        "score.match_point_conversion_rate",
        "Points won when the team could win the match with the next point.",
        "Played match-point opportunities for the team with a known winner.",
        "point",
        _TEAM,
        rules=("point", "score"),
        definition_version="2",
    ),
    MetricDefinition(
        "point.terminal_cause_count",
        "Points lost with the selected adjudicated terminal cause.",
        "Losses with an adjudicated cause. Player counts require attribution to a losing player.",
        "point",
        _PLAYER_TEAM,
        count_relation="subset_count",
        rules=("point", "terminal_cause"),
        required_filters=("terminal_cause",),
        definition_version="4",
    ),
    MetricDefinition(
        "point.forced_error_count",
        "Points lost with a manually confirmed forced error.",
        "Losses with a manually confirmed error assessment. Player counts require individual attribution.",
        "point",
        _PLAYER_TEAM,
        count_relation="subset_count",
        rules=("point", "error_assessment"),
    ),
    MetricDefinition(
        "point.unforced_error_count",
        "Points lost with a manually confirmed unforced error.",
        "Losses with a manually confirmed error assessment. Player counts require individual attribution.",
        "point",
        _PLAYER_TEAM,
        count_relation="subset_count",
        rules=("point", "error_assessment"),
    ),
    *(
        MetricDefinition(
            metric_id,
            label,
            "Non-serve shots with adjudicated immediate outcomes in the selected condition.",
            "shot_attempt",
            _SCORING_TEAM_PLAYER,
            rules=("shot_analysis_condition", "shot_analysis_outcome"),
            bin_axes=("stroke", "zone"),
        )
        for metric_id, label in zip(
            SHOT_MISS_RESULTS,
            ("Immediate shot misses", "Net errors", "Long errors", "Wide errors", "Long and wide errors"),
            strict=True,
        )
    ),
    MetricDefinition(
        "shot.mean_speed",
        "Mean outgoing ball speed (km/h)",
        "Non-serve shots with a measured outgoing speed in the selected condition.",
        "shot_attempt",
        _SCORING_TEAM_PLAYER,
        count_relation="mean",
        rules=("shot_analysis_condition", "shot_analysis_measurement"),
        bin_axes=("stroke", "zone"),
    ),
    MetricDefinition(
        "shot.mean_contact_height",
        "Mean contact height (m)",
        "Non-serve shots with a measured contact height in the selected condition.",
        "shot_attempt",
        _SCORING_TEAM_PLAYER,
        count_relation="mean",
        rules=("shot_analysis_condition", "shot_analysis_measurement"),
        bin_axes=("stroke", "zone"),
    ),
    MetricDefinition(
        "conditional.shot_error_rate",
        "Immediate terminal net/out errors in non-serve bins, or faults in serve-attempt bins.",
        "Actual shots in the selected bins with independently adjudicated outcomes. Serve numbers must be independent of the attempt's own result.",
        "shot_attempt",
        _PLAYER_TEAM,
        rules=("shot_attempts", "shot_error", "shot_error_role"),
        bin_axes=tuple(axis for axis in _SHOT_AXES if axis != "shot_role"),
        required_filters=("shot_role",),
        definition_version="5",
    ),
    MetricDefinition(
        "conditional.landing_out_rate",
        "Observed landings with a confirmed out decision, optionally for a selected out subtype.",
        "Shots with an observed landing in the selected zone and an independently reviewed line decision.",
        "shot_attempt",
        _PLAYER_TEAM,
        rules=("observed_landing",),
        bin_axes=_LANDING_AXES,
        definition_version="5",
    ),
    MetricDefinition(
        "conditional.landing_geometry_out_rate",
        "Observed landings that S4 geometry calls out, optionally for a selected out subtype. This is a geometry candidate, not a confirmed line call.",
        "Shots with an observed landing in the selected zone and a decisive S4 in or out call. Uncertain calls are unknown.",
        "shot_attempt",
        _PLAYER_TEAM,
        rules=("observed_landing", "geometry_line_call"),
        bin_axes=_LANDING_AXES,
    ),
    MetricDefinition(
        "conditional.landing_point_win_rate",
        "Unique points won that contain a qualifying shot with an observed landing in the selected zone.",
        "Unique points containing a qualifying observed landing in the selected zone, with known winners. Unobserved possible landings leave membership unknown.",
        "point",
        _PLAYER_TEAM,
        rules=("point", "conditional_points", "observed_landing"),
        bin_axes=_LANDING_AXES,
        definition_version="3",
    ),
)

METRIC_DEFINITIONS: Mapping[str, MetricDefinition] = MappingProxyType(
    {definition.metric_id: definition for definition in _DEFINITIONS}
)
SCORE_METRICS = frozenset(
    definition.metric_id for definition in _DEFINITIONS if "score" in definition.rules
)
METRIC_DEFINITION_FIELDS = (
    *MetricDefinition.__dataclass_fields__,
    "value_kind",
    "evidence_keys",
)


def unique_point_bins(keys: Iterable[PointBinKey]) -> frozenset[PointBinKey]:
    """Deduplicate points independently for each subject and condition bin."""
    unique: set[PointBinKey] = set()
    for key in keys:
        if not isinstance(key[0], MatchPointId):
            raise ValueError("Pass MatchPointId with the match ID and match point key")
        unique.add(key)
    return frozenset(unique)


def counted_terminal_cause(
    cause: TerminalCause, source: TerminalCauseSource
) -> TerminalCause | None:
    """Return the one eligible point cause, independent of serve fault causes."""
    if cause != "unknown" and cause in TERMINAL_CAUSES_BY_SOURCE.get(source, ()):
        return cause
    return None


def counted_error_assessment(
    assessment: ErrorAssessment, source: str | None
) -> ErrorAssessment | None:
    return (
        assessment
        if assessment != "undetermined" and source == "manual_confirmed"
        else None
    )


def metric_status(denominator: int, unknown_count: int) -> MetricStatus:
    if denominator == 0:
        return "unavailable"
    return "partial" if unknown_count else "complete"


def rate_bounds(numerator: int, denominator: int, excluded_count: int) -> tuple[float, float]:
    candidate_denominator = denominator + excluded_count
    return numerator / candidate_denominator, (numerator + excluded_count) / candidate_denominator


@dataclass(frozen=True)
class MetricRecord:
    """An aggregate with the evidence required to interpret its coverage."""

    metric_id: str
    definition_version: str
    subject_type: SubjectType
    subject_id: str
    filters: dict[str, Any]
    bin_version: str | None
    numerator: int
    denominator: int
    value: float | None
    candidate_count: int
    resolved_count: int
    unknown_count: int
    excluded_by_reason: dict[str, int]
    status: MetricStatus
    source_ids: dict[str, list[SourceId]]

    estimate_kind: EstimateKind
    lower_bound: float | None = None
    upper_bound: float | None = None

    def __post_init__(self) -> None:
        self.validate()

    @classmethod
    def from_record(cls, row: Mapping[str, Any]) -> Self:
        if row.get("estimate_kind") is None:
            raise ValueError("Missing required metric estimate_kind")
        return cls(**{field.name: row[field.name] for field in fields(cls) if field.name in row})

    @property
    def practical_estimate(self) -> PracticalEstimate | None:
        confirmation = self.filters.get("confirmation_evidence")
        if not isinstance(confirmation, dict) or "practical_estimate" not in confirmation:
            return None
        estimate = confirmation["practical_estimate"]
        if not isinstance(estimate, dict):
            raise ValueError("Practical estimate evidence must be an object")
        return PracticalEstimate.from_record(estimate)

    def validate(self) -> None:
        definition = METRIC_DEFINITIONS.get(self.metric_id)
        if definition is None:
            raise ValueError(f"Unknown metric ID {self.metric_id}")
        if self.definition_version != definition.definition_version:
            raise ValueError(
                f"{self.metric_id} definition version {self.definition_version} differs from "
                f"the current version {definition.definition_version}. Regenerate with metrics generate."
            )
        if self.subject_type not in definition.subject_types or not self.subject_id:
            raise ValueError("Invalid metric subject")

        if not isinstance(self.filters, dict):
            raise ValueError("Metric filters must be an object")
        for key in definition.required_filters:
            if not self.filters.get(key):
                raise ValueError(f"Missing required metric filter {key}")
        if self.metric_id == "point.terminal_cause_count":
            cause = self.filters["terminal_cause"]
            if cause == "unknown" or cause not in get_args(TerminalCause):
                raise ValueError(
                    "A terminal cause count requires a known terminal cause"
                )
        if self.metric_id == "conditional.shot_error_rate":
            role = self.filters["shot_role"]
            if not isinstance(role, str) or role not in _SHOT_ROLE_FILTERS:
                raise ValueError("shot_role must be serve, return, rally or non_serve")
        bins = self.filters.get("bins", {})
        if not isinstance(bins, dict) or any(
            axis not in definition.bin_axes or not isinstance(key, str) or not key
            for axis, key in bins.items()
        ):
            raise ValueError("Unsupported metric bin")
        if definition.bin_axes and (not bins or not self.bin_version):
            raise ValueError("Binned metrics require condition bins and bin_version")
        if self.metric_id in SHOT_ANALYSIS_METRICS and (
            self.bin_version not in READABLE_CONTACT_ZONE_VERSIONS
            or ("stroke" in bins and bins["stroke"] not in ANALYSIS_STROKES)
            or ("zone" in bins and bins["zone"] not in CONTACT_ZONES)
        ):
            raise ValueError("Invalid shot analysis conditions or bin_version")
        if self.metric_id in SERVE_METRIC_AXES and (
            self.bin_version != SERVE_ANALYSIS_VERSION
            or set(bins) != set(SERVE_METRIC_AXES[self.metric_id])
            or any(value not in SERVE_BIN_VALUES[axis] for axis, value in bins.items())
        ):
            raise ValueError("Invalid serve analysis conditions or bin_version")

        if not isinstance(self.excluded_by_reason, dict):
            raise ValueError("excluded_by_reason must be an object")
        counts = (
            self.numerator,
            self.denominator,
            self.candidate_count,
            self.resolved_count,
            self.unknown_count,
            *self.excluded_by_reason.values(),
        )
        if any(type(count) is not int or count < 0 for count in counts):
            raise ValueError("Metric counts must be nonnegative integers")
        excluded_count = sum(self.excluded_by_reason.values())
        if (
            self.candidate_count
            != self.resolved_count + self.unknown_count + excluded_count
        ):
            raise ValueError(
                "Candidate counts must account for resolved, unknown and excluded cases"
            )
        if self.denominator != self.resolved_count:
            raise ValueError("denominator must equal resolved_count")
        if self.status != metric_status(self.denominator, self.unknown_count):
            raise ValueError("Metric status disagrees with resolved and unknown counts")
        if self.denominator == 0:
            if self.value is not None or self.numerator:
                raise ValueError(
                    "An empty denominator requires a null value and zero numerator"
                )
        elif definition.count_relation in ("exact_count", "mean") and self.numerator != self.denominator:
            raise ValueError("Exact counts and means require numerator equal to denominator")
        elif (
            definition.count_relation != "multi_per_unit"
            and self.numerator > self.denominator
        ):
            raise ValueError("Metric numerator exceeds denominator")
        self._validate_evidence(definition)
        self._validate_estimate(definition)
        if (practical := self.practical_estimate) is not None:
            practical.validate(definition.value_kind)
            self._validate_practical_interval(definition, practical)

    def _validate_practical_interval(
        self, definition: MetricDefinition, practical: PracticalEstimate
    ) -> None:
        low, high = practical.lower_bound, practical.upper_bound
        unresolved = practical.unresolved_point_count
        if low is None and high is None and unresolved is None:
            return
        if (
            definition.unit != "point"
            or definition.value_kind != "rate"
            or type(unresolved) is not int
            or not 0 <= unresolved <= practical.unknown_count
            or practical.denominator + unresolved == 0
            or low is None or high is None
            or type(low) not in (int, float)
            or type(high) not in (int, float)
            or not 0 <= low <= high <= 1
        ):
            raise ValueError("Practical intervals require a point rate and unresolved point count")
        expected_low, expected_high = rate_bounds(
            practical.numerator, practical.denominator, unresolved
        )
        if not (
            isclose(low, expected_low, rel_tol=1e-12)
            and isclose(high, expected_high, rel_tol=1e-12)
        ):
            raise ValueError("Practical interval disagrees with its point counts")

    def _validate_estimate(self, definition: MetricDefinition) -> None:
        if self.metric_id == POSITION_METRIC and self.estimate_kind not in ("reference", "unavailable"):
            raise ValueError("Position zone shares use reference values or are unavailable")
        low, high = self.lower_bound, self.upper_bound
        if self.estimate_kind == "bounds":
            if (
                definition.value_kind != "rate" or self.value is not None
                or low is None or high is None
                or type(low) not in (int, float) or type(high) not in (int, float)
                or not isfinite(low) or not isfinite(high) or not 0 <= low <= high <= 1
            ):
                raise ValueError("Bounds require a rate interval in [0, 1] and null value")
            self._validate_bounds(definition, low, high)
        elif low is not None or high is not None:
            raise ValueError("Only bounds estimates may have interval endpoints")
        elif self.estimate_kind in ("exact", "reference") and self.denominator > 0:
            self._validate_value(definition)
        elif self.estimate_kind != "unavailable" or self.denominator != 0:
            raise ValueError("Estimate kind disagrees with the resolved observations")

    def _validate_bounds(self, definition: MetricDefinition, low: float, high: float) -> None:
        confirmation = self.filters.get("confirmation_evidence")
        excluded_counts = {
            reason: count for reason, count in self.excluded_by_reason.items()
            if reason in OUTCOME_DEPENDENT_EXCLUSIONS and count
        }
        excluded_count = sum(excluded_counts.values())
        if not excluded_count:
            raise ValueError("Bounds require at least one outcome-dependent exclusion")
        denominator = definition.evidence_keys["denominator"]
        excluded = self.source_ids.get(f"excluded_{denominator.removeprefix('denominator_')}", [])
        units = confirmation.get("excluded_units") if isinstance(confirmation, dict) else None
        if (
            len(excluded) != excluded_count
            or set(excluded).intersection(self.source_ids.get(denominator, ()))
            or not isinstance(units, dict)
            or units.keys() != {str(unit) for unit in excluded}
            or any(not isinstance(unit, dict) for unit in units.values())
            or Counter(str(unit.get("reason")) for unit in units.values()) != excluded_counts
        ):
            raise ValueError("Bounds excluded units must agree with their evidence and reason counts")
        for unit in units.values():
            if SCORE_CANDIDATE_OUTCOMES in unit:
                self._validate_score_candidate_outcomes(definition, unit)
        expected_low, expected_high = rate_bounds(self.numerator, self.denominator, excluded_count)
        if not (isclose(low, expected_low, rel_tol=1e-12) and isclose(high, expected_high, rel_tol=1e-12)):
            raise ValueError("Bounds endpoints disagree with the independent counts and excluded units")

    def _validate_score_candidate_outcomes(
        self, definition: MetricDefinition, unit: Mapping[str, Any],
    ) -> None:
        options = unit[SCORE_CANDIDATE_OUTCOMES]
        score_route = (
            ConfirmationRoute.AUTO_GAME_LEDGER if definition.unit == "game"
            else ConfirmationRoute.AUTO_SCORE_OPPORTUNITY
        )
        route = (
            score_route if self.metric_id in SCORE_METRICS
            else SEQUENCE_SERVICE_RATE_ROUTES.get(self.metric_id)
            if self.filters.get("mode") == ANNOTATED_SEQUENCE
            else None
        )
        if (
            route is None
            or unit.get("route") != route.value
            or not isinstance(options, list)
            or any(option not in get_args(ScoreRateOutcome) for option in options)
            or options != sorted(set(options))
            or not {"won", "lost"}.intersection(options)
        ):
            raise ValueError("Candidate bound evidence requires a feasible outcome on its confirmation route")

    def _validate_value(self, definition: MetricDefinition) -> None:
        if definition.count_relation == "mean":
            confirmation = self.filters.get("confirmation_evidence")
            total = confirmation.get("measurement_sum") if isinstance(confirmation, dict) else None
            if not isinstance(total, (int, float)) or isinstance(total, bool) or not isfinite(total):
                raise ValueError("A mean requires a finite measurement sum")
            expected = total / self.denominator
        elif definition.count_relation == "ratio":
            expected = self.numerator / self.denominator
        else:
            expected = self.numerator
        if (
            self.value is None
            or isinstance(self.value, bool)
            or not isclose(self.value, expected, rel_tol=1e-12)
        ):
            raise ValueError(
                "Metric value disagrees with its numerator and denominator"
            )

    def _validate_evidence(self, definition: MetricDefinition) -> None:
        if not isinstance(self.source_ids, dict):
            raise ValueError("source_ids must be an object")
        for group, ids in self.source_ids.items():
            if not isinstance(ids, list) or any(
                not (type(item) is int and item > 0)
                and not (isinstance(item, str) and item.strip())
                for item in ids
            ):
                raise ValueError(f"source_ids[{group}] must contain valid IDs")
            if len(set(ids)) != len(ids):
                raise ValueError(f"source_ids[{group}] must contain unique IDs")
        keys = definition.evidence_keys
        evidence: dict[str, set[SourceId]] = {}
        for role, count in (
            ("numerator", self.numerator),
            ("denominator", self.denominator),
        ):
            key = keys[role]
            group_ids = self.source_ids.get(key)
            if group_ids is None and self.denominator:
                raise ValueError(f"Missing source_ids evidence group {key}")
            evidence[role] = set(group_ids or ())
            if len(evidence[role]) != count:
                raise ValueError(f"source_ids[{key}] count must match {role}")
        if (
            definition.count_relation != "multi_per_unit"
            and not evidence["numerator"] <= evidence["denominator"]
        ):
            raise ValueError(
                "Numerator evidence must be a subset of denominator evidence"
            )

    def to_record(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)
