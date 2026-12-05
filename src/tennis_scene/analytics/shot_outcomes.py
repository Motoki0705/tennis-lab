"""Select the immediate shot outcome shared by miss metrics and shot rows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

from src.tennis_scene.analytics.statistics_confirmation import (
    CONFIRMATION_POLICIES,
    OUTCOME_DEPENDENT_CONFIRMATION,
    ConfirmationRoute,
)
from src.tennis_scene.analytics.statistics_outcomes import SHOT_ERRORS

if TYPE_CHECKING:
    from src.tennis_scene.analytics.statistics_inputs import Contact
    from src.tennis_scene.analytics.statistics_line_calls import GeometryLineCall

ShotOutcomeResult = Literal["legal", "net_error", "out_long", "out_wide", "out_both"]
ShotOutcomeKind = Literal["confirmed", "reference", "unavailable"]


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
