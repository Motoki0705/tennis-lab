"""Project the immediate shot result and its existing evidence route."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from src.tennis_scene.analytics.facts.context import Projection
from src.tennis_scene.analytics.facts.contracts import (
    Candidate,
    FactKind,
    FactRecord,
    FactSource,
    SourceKind,
)
from src.tennis_scene.analytics.shot_outcomes import shot_analysis_outcome
from src.tennis_scene.analytics.statistics_confirmation import (
    OUTCOME_DEPENDENT_CONFIRMATION,
    ConfirmationRoute,
)

if TYPE_CHECKING:
    from src.tennis_scene.analytics.statistics_inputs import Contact


def project_shot_outcomes(
    projection: Projection, contacts: Iterable[Contact],
    contact_facts: dict[int, FactRecord],
) -> None:
    terminals = {}
    point_terminals: dict[int, list[FactRecord]] = {}
    for record in projection.records.values():
        if record.kind == FactKind.TERMINAL_CAUSE:
            terminals[record.source.table, record.source.row_id] = record
            if record.subject.point_id is not None and record.source.table != "point_outcome_gt_labels":
                point_terminals.setdefault(record.subject.point_id, []).append(record)
    for shot in contacts:
        outcome = shot_analysis_outcome(shot)
        if outcome.result is None or outcome.source is None:
            continue
        # An estimated subtype still depends on the original GT terminal
        # contact. Preserve its GT links while recording the selection rule.
        route = (
            ConfirmationRoute.GT_TERMINAL
            if outcome.source == ConfirmationRoute.REVIEWED_OUT_SUBTYPE else outcome.source
        )
        links = {
            event_id
            for view in shot.views if view.immediate_route == route
            for event_id in view.evidence_event_ids
        }
        supports = []
        if route in (
            ConfirmationRoute.GT_TERMINAL, ConfirmationRoute.RULE_TERMINAL,
            ConfirmationRoute.REVIEWED_TERMINAL, ConfirmationRoute.NET_STOP,
        ):
            terminal_value = "unreturned" if outcome.result == "legal" else outcome.result
            for view in shot.views:
                if view.immediate_route != route:
                    continue
                if view.outcome_gt is not None:
                    if (record := terminals.get(("point_outcome_gt_labels", view.outcome_gt.label_id))) is not None:
                        supports.append(record)
                else:
                    supports.extend(
                        record for record in point_terminals.get(view.event["point_id"], ())
                        if record.value == terminal_value
                    )
        if route in (ConfirmationRoute.CONTINUED_PLAY, ConfirmationRoute.ESTIMATED_REPLY):
            kind = SourceKind.CONTINUED_PLAY
        elif outcome.geometry_line_call is not None:
            kind = SourceKind.GEOMETRY_ESTIMATED if shot.geometry_inputs.get("line") else SourceKind.GEOMETRY_OBSERVED
        elif route == ConfirmationRoute.GT_TERMINAL:
            kind = SourceKind.OUTCOME_GT
        elif route == ConfirmationRoute.REVIEWED_TERMINAL:
            kind = SourceKind.MANUAL_CONFIRMED
        else:
            view = next(view for view in shot.views if view.immediate_route == route)
            kind = SourceKind(view.immediate_source or "unknown")
        source = FactSource("ball_events", shot.id, kind, "immediate_result")
        held = outcome.hold_reason == OUTCOME_DEPENDENT_CONFIRMATION
        prediction = Candidate(outcome.result, source) if held else None
        disputed = sorted({
            view.disputed_reply.label_id for view in shot.views if view.disputed_reply is not None
        })
        dependencies = [
            contact_facts[event_id]
            for event_id in sorted(links | {view.id for view in shot.views})
            if event_id in contact_facts
        ]
        projection.add(
            FactKind.SHOT_OUTCOME, projection.event_subject(shot.id), source,
            value=None if held else outcome.result,
            prediction=prediction, candidates=(prediction,) if prediction else (),
            reason=outcome.hold_reason,
            dependencies=(*dependencies, *supports),
            metadata={
                "confirmation_route": outcome.source,
                "evidence_event_ids": sorted(links),
                "evidence_geometry_ids": list(outcome.geometry_line_call.shot_geometry_ids)
                if outcome.geometry_line_call is not None else [],
                "terminal_fact_ids": sorted({record.id for record in supports}),
                "outcome_gt_label_ids": sorted({
                    view.outcome_gt.label_id for view in shot.views
                    if view.immediate_route == route and view.outcome_gt is not None
                }),
                **({"disputed_by_label_ids": disputed} if disputed else {}),
            },
        )
