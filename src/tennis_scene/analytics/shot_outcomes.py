"""Select the immediate shot outcome shared by miss metrics and shot rows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

from src.tennis_scene.analytics.facts.contracts import FactKind
from src.tennis_scene.analytics.facts.metric_evidence import PracticalSource
from src.tennis_scene.analytics.facts.statistics_reading import (
    StatisticsReading,
    practical_sources,
)
from src.tennis_scene.analytics.shot_analysis import ContactZone
from src.tennis_scene.analytics.statistics_attribution import only_known
from src.tennis_scene.analytics.statistics_confirmation import (
    CONFIRMATION_POLICIES,
    GEOMETRY_LANDING_MISSING,
    OUTCOME_DEPENDENT_CONFIRMATION,
    ConfirmationRoute,
)
from src.tennis_scene.analytics.statistics_estimates import EstimatedInput
from src.tennis_scene.analytics.statistics_line_calls import (
    GeometryLineCall,
    landing_region_matches,
)
from src.tennis_scene.analytics.statistics_outcomes import OUT_CAUSES, SHOT_ERRORS

if TYPE_CHECKING:
    from src.tennis_scene.analytics.statistics_inputs import Contact

ShotOutcomeResult = Literal["legal", "net_error", "out_long", "out_wide", "out_both", "other"]
ShotOutcomeKind = Literal["confirmed", "reference", "unavailable"]
LandingResult = Literal["in", "out_long", "out_wide", "out_both"]
GEOMETRY_OUTCOME_CONFLICT = "geometry_conflicts_with_shot_outcome"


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


def practical_landing(shot: Contact, reading: StatisticsReading | None) -> PracticalLanding | None:
    """Read the ledger's call for the bounce that belongs to this contact."""
    if shot.disputed_landing:
        return None
    row = shot.landing_geometry
    if reading is None or row is None or not shot.geometry_line_call_allowed or shot.eligibility_reason:
        return None
    if row.get("landing_missing_reason") == "no_active_ball":
        return None
    admitted = reading.admission(FactKind.LANDING_RESULT, "shot_geometry_features", row["id"])
    if admitted is None:
        return None
    view = next((view for view in shot.views if view.id == row["ball_event_id"]), None)
    if view is None or view.excluded is not None or not landing_region_matches(view, row):
        return None
    result: LandingResult = admitted.value
    if (result == "in" and shot.first_serve_has_second_opportunity) or (
        shot.landing_call is not None and shot.landing_call != result
    ):
        return None
    if shot.shot_analysis_line_hold not in (None, GEOMETRY_LANDING_MISSING, "geometry_line_call_uncertain"):
        return None
    return PracticalLanding(result, practical_sources(admitted))


def practical_zone(
    shot: Contact, reading: StatisticsReading | None,
) -> tuple[ContactZone | None, tuple[PracticalSource, ...]]:
    if reading is None or shot.zone.missing_reason == "overlapping_contact_zones_conflict":
        return shot.zone.zone, ()
    rows = [reading.admission(FactKind.CONTACT_ZONE, "shot_geometry_features", row_id)
            for row_id in shot.geometry_ids]
    zone = only_known(entry.value for entry in rows if entry is not None)
    sources = tuple(sorted({
        source for entry in rows if entry is not None and entry.value == zone
        for source in practical_sources(entry)
    }))
    return zone, sources


@dataclass(frozen=True)
class PracticalShotOutcome:
    result: ShotOutcomeResult
    sources: tuple[PracticalSource, ...]


def practical_shot_outcome(
    shot: Contact, reading: StatisticsReading | None,
    *, include_reviewed_subtype: bool = True,
) -> PracticalShotOutcome | None:
    if (
        reading is None or shot.analysis_exclusion is not None or shot.eligibility_reason is not None
        or (shot.role is None and shot.stroke is None)
    ):
        return None
    base = practical_contact_sources(shot, reading)
    records = [
        record for view in shot.views
        if (record := reading.admission(FactKind.SHOT_OUTCOME, "ball_events", view.id)) is not None
        and (
            include_reviewed_subtype
            or (record.original.metadata or {}).get("confirmation_route") != ConfirmationRoute.REVIEWED_OUT_SUBTYPE
        )
    ]
    selected = only_known(row.value for row in records)
    if selected is not None:
        keys = {key for row in records for key in practical_sources(row)}
        return PracticalShotOutcome(selected, tuple(sorted(keys.union(base))))
    if records:
        return None
    if (
        shot.geometry is None or shot.geometry["quality_json"].get("landing_region") != "opponent_half"
        or (landing := practical_landing(shot, reading)) is None
    ):
        return None
    result = "legal" if landing.result == "in" else landing.result
    return PracticalShotOutcome(result, tuple(sorted(set(base).union(landing.sources))))


def practical_contact_sources(shot: Contact, reading: StatisticsReading) -> tuple[PracticalSource, ...]:
    views = [view for view in shot.views if view.excluded is None]
    return (
        *reading.shot_sources(view.id for view in views),
        *reading.identity_sources(
            tuple(row for view in views for row in view.attribution.identity_ids),
            tuple(row for view in views for row in view.attribution.pair_ids),
        ),
    )


def reviewed_out_subtype(shot: Contact) -> EstimatedInput | None:
    """Resolve only a disagreement between two out calls on a bound reviewed shot."""
    call = shot.shot_analysis_line_call
    if call is None or call.result not in OUT_CAUSES or shot.shot_analysis_line_hold is not None:
        return None
    if len(shot.views) != 1 or shot.analysis_exclusion or shot.eligibility_reason:
        return None
    [view] = shot.views
    gt = view.outcome_gt
    if (
        view.immediate_route != ConfirmationRoute.GT_TERMINAL or gt is None
        or gt.confidence != "high" or gt.source_kind not in ("human_reviewed", "human_corrected")
        or view.immediate not in OUT_CAUSES or view.immediate == call.result
    ):
        return None
    return EstimatedInput(
        "point_outcome_gt_labels", gt.label_id, "out_subtype", GEOMETRY_OUTCOME_CONFLICT,
        ConfirmationRoute.REVIEWED_OUT_SUBTYPE.value,
        {"result": view.immediate, "geometry": call.result, "shot_geometry_ids": list(call.shot_geometry_ids),
         "ball_event_id": view.id},
    )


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
    if geometry is not None and hold is None and (
        route == ConfirmationRoute.GEOMETRY_LINE_CALL or route not in policy.independent
    ):
        candidate = "legal" if geometry.result == "in" else geometry.result
        if result is not None and candidate != result:
            if shot.reviewed_out is not None:
                return ShotOutcome(cast(ShotOutcomeResult, result), "reference", ConfirmationRoute.REVIEWED_OUT_SUBTYPE)
            return ShotOutcome(None, "unavailable", None, GEOMETRY_OUTCOME_CONFLICT)
        return ShotOutcome(
            cast(ShotOutcomeResult, candidate),
            "reference",
            ConfirmationRoute.GEOMETRY_LINE_CALL,
            geometry_line_call=geometry,
        )
    generic_failure = result == "other" and route == ConfirmationRoute.ESTIMATED_SHOT_FAILURE
    if result not in ("legal", *SHOT_ERRORS) and not generic_failure:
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
