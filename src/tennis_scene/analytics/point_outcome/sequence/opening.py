"""Identify the first serving team and its observed court end."""

from __future__ import annotations

from dataclasses import dataclass, replace

from src.tennis_scene.analytics.geometry import SERVE_SUBTYPES
from src.tennis_scene.analytics.point_outcome.contact_timing import (
    CONTACT_TIME_ORDER_UNRESOLVED,
)
from src.tennis_scene.analytics.point_outcome.evidence import FlightEvidence
from src.tennis_scene.analytics.point_outcome.rules import court_side
from src.tennis_scene.analytics.point_outcome.sequence.contracts import MatchInput
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    resolve_clip_timing,
)
from src.tennis_scene.analytics.point_outcome.sequence_settings import (
    SequenceRules,
    bounded_contacts_enabled,
)
from src.utils.tennis_scoring import CourtEnd, ScoreCount


@dataclass(frozen=True, slots=True)
class OpeningEnd:
    end: CourtEnd | None
    source_event_id: str | None = None
    hold_reason: str | None = None


def _opening_end(observed: MatchInput, sequence_rules: SequenceRules) -> OpeningEnd:
    first = observed.clips[0]
    if bounded_contacts_enabled(sequence_rules):
        first = resolve_clip_timing(first)
    shot = next(
        (event for event in first.events if event.in_point and event.kind == "shot"),
        None,
    )
    if shot is None or shot.subtype not in SERVE_SUBTYPES:
        return OpeningEnd(None, hold_reason="opening_serve_unobserved")
    if shot.source_event_id in first.ambiguous_order:
        return OpeningEnd(None, shot.source_event_id, CONTACT_TIME_ORDER_UNRESOLVED)
    coverage = first.track.event_coverage
    timing = first.timing.get(shot.source_event_id)
    latest = timing.admissible[1] if timing is not None else shot.frame
    if coverage is not None and not coverage[:latest].all():
        return OpeningEnd(
            None, shot.source_event_id, "opening_serve_lead_in_unobserved"
        )
    end = court_side(shot.court_side)
    evidence = FlightEvidence(
        first.track,
        (shot,),
        observed.profile,
        corroborate=shot.status == "probable",
        interval_timing=timing is not None,
    )
    if (
        end is None
        or not evidence.contact_is_supported(shot)
        or not evidence.covers(*evidence.window(shot))
    ):
        return OpeningEnd(None, shot.source_event_id, "opening_serve_end_unobserved")
    return OpeningEnd(end, shot.source_event_id)


def first_server_as_a(
    observed: MatchInput, *, sequence_rules: SequenceRules
) -> tuple[MatchInput, OpeningEnd | None]:
    """Name the opening server A at a 0–0 match start using observed contacts."""
    if any(item.count != ScoreCount() for item in observed.setup.initial):
        return observed, None
    opening = _opening_end(observed, sequence_rules)
    setup = replace(
        observed.setup,
        initial=tuple(
            replace(item, first_server="A", team_a_end=opening.end)
            for item in observed.setup.initial
        ),
    )
    return replace(observed, setup=setup), opening
