"""One unit of a metric population, with its result and the evidence behind it."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

from src.tennis_scene.analytics.facts.metric_evidence import PracticalSource
from src.tennis_scene.analytics.metrics import ScoreRateOutcome, SubjectType
from src.tennis_scene.analytics.shot_outcomes import GEOMETRY_OUTCOME_CONFLICT
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_confirmation import (
    GEOMETRY_LANDING_MISSING,
    GT_SERVE_ROUTE_REASONS,
    ConfirmationRoute,
)
from src.tennis_scene.analytics.statistics_estimates import EstimatedInput
from src.tennis_scene.analytics.statistics_inputs import Contact
from src.tennis_scene.analytics.statistics_line_calls import GeometryLineCall
from src.tennis_scene.analytics.statistics_outcome_gt import GtRef, attempt_gt_ref
from src.tennis_scene.analytics.statistics_serves import (
    OUTCOME_GT_NUMBERING,
    gt_released_context_hold,
)

GT_ROUTES = frozenset({
    ConfirmationRoute.GT_TERMINAL, ConfirmationRoute.REVIEWED_OUT_SUBTYPE, *GT_SERVE_ROUTE_REASONS,
})
NUMBERED_POINT_METRICS = {
    "serve.first_in_rate",
    "serve.first_point_win_rate",
    "serve.second_point_win_rate",
}


@dataclass(frozen=True)
class Sample:
    id: int | None
    numerator_ids: tuple[int, ...] | None = None
    reason: str | None = None
    excluded: bool = False
    shots: tuple[int, ...] = ()
    points: tuple[int, ...] = ()
    attempts: tuple[int, ...] = ()
    pairs: tuple[int, ...] = ()
    number_basis: str | None = None
    route: ConfirmationRoute | None = None
    outcome_gt: tuple[GtRef, ...] = ()
    candidate_outcomes: tuple[ScoreRateOutcome, ...] = ()
    geometry_line_call: GeometryLineCall | None = None
    legal_serve_gt_label_ids: tuple[int, ...] = ()
    sequence_points: tuple[int, ...] = ()
    geometry_ids: tuple[int, ...] = ()
    measurement: float | None = None
    estimated_measurement: bool = False
    practical_sources: tuple[PracticalSource, ...] = ()
    estimates: tuple[EstimatedInput, ...] = ()

    def with_estimates(self, *inputs: EstimatedInput) -> Sample:
        return replace(self, estimates=(*self.estimates, *inputs)) if inputs else self


def with_outcome_gt(
    sample: Sample, refs: Iterable[GtRef | None], *, used: bool | None = None
) -> Sample:
    """Record the GT labels of a sample whose result came through a GT route.

    ``used`` marks a fixed-route sample whose underlying fact came from the GT.
    """
    if not (sample.route in GT_ROUTES if used is None else used):
        return sample
    found = tuple(
        sorted({ref for ref in refs if ref is not None}, key=lambda ref: ref.label_id)
    )
    if not found:
        raise ValueError(f"GT route {sample.route} has no GT label reference")
    return replace(sample, outcome_gt=found)


def with_legal_serve_gt(sample: Sample, refs: Iterable[GtRef], starts: Iterable[GtRef | None]) -> Sample:
    known = set(refs)
    added = {ref for ref in starts if ref is not None and ref not in known}
    traced = with_outcome_gt(sample, known | added, used=bool(known or added))
    return replace(traced, legal_serve_gt_label_ids=tuple(sorted(ref.label_id for ref in added)))


def resolved_unit(event_id: int, value: bool, **evidence: Any) -> Sample:
    return Sample(event_id, (event_id,) if value else (), **evidence)


def unknown_unit(event_id: int | None, reason: str) -> Sample:
    return Sample(event_id, reason=reason)


def excluded_unit(event_id: int | None, reason: str) -> Sample:
    return Sample(event_id, reason=reason, excluded=True)


def geometry_unresolved(event_id: int, reason: str) -> Sample:
    if reason == GEOMETRY_LANDING_MISSING:
        return Sample(event_id, reason=reason, excluded=True, route=ConfirmationRoute.GEOMETRY_LANDING_MISSING)
    return unknown_unit(event_id, reason)


def common_number_basis(bases: Iterable[str]) -> str:
    values = set(bases)
    if not values:
        return "numbering_basis_unavailable"
    return next(iter(values)) if len(values) == 1 else "multiple_numbering_bases"


@dataclass(frozen=True)
class Subject:
    kind: SubjectType
    id: str


def trace_geometry_numbering(sample: Sample, numbered: Iterable[tuple[Row, str]]) -> Sample:
    refs = tuple(
        ref for attempt, basis in numbered
        if (basis == OUTCOME_GT_NUMBERING or gt_released_context_hold(attempt) is not None)
        and (ref := attempt_gt_ref(attempt)) is not None
    )
    return with_outcome_gt(sample, refs, used=bool(refs))


def exclude_disputed_landing(event_id: int | None, shot: Contact) -> Sample:
    return excluded_unit(event_id, GEOMETRY_OUTCOME_CONFLICT).with_estimates(
        *shot.immediate_estimates,
        EstimatedInput("ball_events", shot.id, "landing_applicable", GEOMETRY_OUTCOME_CONFLICT,
                       "exclude_disputed_landing", False),
    )
