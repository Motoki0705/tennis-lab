"""Select the immediate shot outcome shared by miss metrics and shot rows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

from src.tennis_scene.analytics.practical_estimates import PracticalSource
from src.tennis_scene.analytics.statistics_confirmation import (
    CONFIRMATION_POLICIES,
    GEOMETRY_LANDING_MISSING,
    OUTCOME_DEPENDENT_CONFIRMATION,
    ConfirmationRoute,
)
from src.tennis_scene.analytics.statistics_line_calls import (
    GeometryLineCall,
    landing_region_matches,
)
from src.tennis_scene.analytics.statistics_outcomes import OUT_CAUSES, SHOT_ERRORS
from src.tennis_scene.analytics.statistics_serves import (
    serve_context_hold,
    serve_number_evidence,
)

if TYPE_CHECKING:
    from src.tennis_scene.analytics.statistics_attribution import Row
    from src.tennis_scene.analytics.statistics_inputs import Contact

ShotOutcomeResult = Literal["legal", "net_error", "out_long", "out_wide", "out_both"]
ShotOutcomeKind = Literal["confirmed", "reference", "unavailable"]
LandingResult = Literal["in", "out_long", "out_wide", "out_both"]


@dataclass(frozen=True)
class ShotOutcome:
    result: ShotOutcomeResult | None
    kind: ShotOutcomeKind
    source: ConfirmationRoute | None
    hold_reason: str | None = None
    geometry_line_call: GeometryLineCall | None = None

    def to_record(self) -> dict[str, str | None]:
        return {
            "result": self.result,
            "kind": self.kind,
            "source": self.source,
            "hold_reason": self.hold_reason,
        }


@dataclass(frozen=True)
class PracticalLanding:
    result: LandingResult
    sources: tuple[PracticalSource, ...]


def practical_landing(shot: Contact) -> PracticalLanding | None:
    """Read the line call for the representative bounce when its context agrees."""
    row = shot.geometry
    if row is None or not shot.geometry_line_call_allowed or shot.eligibility_reason is not None:
        return None
    holds = (shot.practical_line_hold, shot.reference_line_hold, shot.shot_analysis_line_hold)
    if any(hold not in (None, GEOMETRY_LANDING_MISSING, "geometry_line_call_uncertain") for hold in holds):
        return None
    source = row.get("landing_source_kind")
    if source not in ("observed", "estimated"):
        return None
    view = next((view for view in shot.views if view.id == row["ball_event_id"]), None)
    if view is None or view.event["status"] != "certain" or not landing_region_matches(view, row):
        return None
    result = row.get("landing_result")
    sources: tuple[PracticalSource, ...] = (
        "estimated_landing" if source == "estimated" else "observed_landing",
    )
    if result == "uncertain":
        result = row["quality_json"].get("line_call_nominal")
        sources = (*sources, "nominal_line_call")
    if result not in ("in", *OUT_CAUSES):
        return None
    if (result == "in" and shot.first_serve_has_second_opportunity) or (
        shot.landing_call is not None and shot.landing_call != result
    ):
        return None
    if any(
        shot_view.excluded is None and (
            (shot_view.immediate in ("legal", "in") and result != "in")
            or (shot_view.immediate in OUT_CAUSES and result != shot_view.immediate)
            or (shot_view.immediate == "fault" and result == "in")
            or shot_view.immediate in ("let", "net_error")
        )
        for shot_view in shot.views
    ):
        return None
    return PracticalLanding(result, sources)


def practical_serve_landing(
    shot: Contact, attempt: Row, *, require_independent_number: bool = True,
) -> PracticalLanding | None:
    evidence = attempt["evidence_json"]
    if (
        shot.role != "serve" or serve_context_hold(attempt) is not None
        or (require_independent_number and serve_number_evidence(attempt)[1] is not None)
        or attempt["result"] == "let" or evidence.get("outcome_gt_conflict")
        or evidence.get("overlapping_conflicts")
    ):
        return None
    landing = practical_landing(shot)
    if landing is not None and (
        attempt["result"] == "unknown" or (attempt["result"] == "in") == (landing.result == "in")
    ):
        return landing
    return None


@dataclass(frozen=True)
class PracticalShotOutcome:
    result: ShotOutcomeResult
    sources: tuple[PracticalSource, ...]


def practical_shot_outcome(
    shot: Contact, *, strict: ShotOutcome | None = None
) -> PracticalShotOutcome | None:
    """Use the selected result, then the representative landing for a held call."""
    outcome = shot_analysis_outcome(shot) if strict is None else strict
    if outcome.result is not None:
        sources: tuple[PracticalSource, ...] = ()
        if outcome.hold_reason == OUTCOME_DEPENDENT_CONFIRMATION:
            sources = ("outcome_dependent",)
        elif outcome.geometry_line_call is not None:
            sources = ("observed_landing",)
        return PracticalShotOutcome(outcome.result, sources)
    geometry = shot.geometry
    if (
        geometry is not None
        and geometry["quality_json"].get("landing_region") == "opponent_half"
        and outcome.hold_reason in (
            GEOMETRY_LANDING_MISSING, "geometry_line_call_uncertain", "immediate_result_unknown",
        )
        and (call := practical_landing(shot)) is not None
    ):
        return PracticalShotOutcome("legal" if call.result == "in" else call.result, call.sources)
    return None


def shot_analysis_outcome(shot: Contact) -> ShotOutcome:
    """Select the outcome under the non-serve miss metrics' confirmation policy."""
    reason = shot.analysis_exclusion or shot.eligibility_reason
    if reason is not None:
        return ShotOutcome(None, "unavailable", None, reason)
    if shot.role is None and shot.stroke is None:
        return ShotOutcome(None, "unavailable", None, "shot_role_unknown")

    outcomes = {
        view.immediate
        for view in shot.views
        if view.immediate is not None
        and view.excluded is None
        and view.context_hold is None
    }
    if len(outcomes) > 1:
        return ShotOutcome(
            None, "unavailable", None, "overlapping_shot_outcome_conflict"
        )

    result = next(iter(outcomes), None)
    policy = CONFIRMATION_POLICIES["shot.miss_rate"]
    route = policy.choose(shot.immediate_routes)
    geometry = shot.shot_analysis_line_call
    hold = shot.shot_analysis_line_hold
    if geometry is not None and hold is None and route not in policy.independent:
        candidate = "legal" if geometry.result == "in" else geometry.result
        if result is not None and candidate != result:
            return ShotOutcome(
                None, "unavailable", None, "geometry_conflicts_with_shot_outcome"
            )
        return ShotOutcome(
            cast(ShotOutcomeResult, candidate),
            "reference",
            ConfirmationRoute.GEOMETRY_LINE_CALL,
            geometry_line_call=geometry,
        )
    if result not in ("legal", *SHOT_ERRORS):
        return ShotOutcome(
            None, "unavailable", None, hold or "immediate_result_unknown"
        )
    if route is None:
        return ShotOutcome(None, "unavailable", None, "immediate_confirmation_unknown")

    confirmed = route == ConfirmationRoute.REVIEWED_TERMINAL or (
        route == ConfirmationRoute.GT_TERMINAL
        and any(
            view.immediate_route == route
            and view.excluded is None
            and view.context_hold is None
            and view.outcome_gt is not None
            and view.outcome_gt.confidence == "high"
            and view.outcome_gt.source_kind in ("human_reviewed", "human_corrected")
            for view in shot.views
        )
    )
    return ShotOutcome(
        cast(ShotOutcomeResult, result),
        "confirmed" if confirmed else "reference",
        route,
        OUTCOME_DEPENDENT_CONFIRMATION if route in policy.outcome_dependent else None,
    )
