"""Project published observations onto the point state machine's inputs."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from itertools import pairwise
from math import ceil, floor, isfinite
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.geometry import BallTrajectory, GeometryEvent
from src.tennis_scene.analytics.identity.pairs import (
    Partition,
    auto_link_spans,
    sidecar_identity_spans,
    stable_court_spans,
)
from src.tennis_scene.analytics.ingest.annotation import SERVE_SUBTYPES, AnnotatedEvent
from src.tennis_scene.analytics.point_outcome.contact_timing import (
    ContactProposal,
    ContactTiming,
    contact_timings,
)
from src.tennis_scene.analytics.point_outcome.scoring import side_for_team
from src.tennis_scene.analytics.point_outcome.sequence_settings import (
    CONTACT_SEARCH_RADIUS_FRAMES,
    CONTACT_TIME_GUARD_FRAMES,
)
from src.tennis_scene.analytics.profiles import CourtNetProfile
from src.tennis_scene.player_identity.sidecars import PlayerIdentitySidecars
from src.tennis_scene.schema import SceneResult
from src.utils.tennis_match import ServiceCourt
from src.utils.tennis_scoring import CourtEnd


@dataclass(frozen=True, slots=True)
class CourtRoster:
    start: int
    end: int
    members: Partition


OutcomeObservationKind = Literal[
    "winner_missing", "cause_missing", "terminal_time_missing", "winner_flipped"
]


@dataclass(frozen=True, slots=True)
class OutcomeObservationEdit:
    terminal_event_id: str
    kind: OutcomeObservationKind


@dataclass(frozen=True, slots=True)
class ClipObservation:
    clip_id: str
    source_start_s: float
    source_end_s: float
    track: BallTrajectory
    events: tuple[GeometryEvent, ...]
    rosters: tuple[CourtRoster, ...] = ()
    added_point_boundary: int | None = None
    outcome_edit: OutcomeObservationEdit | None = None
    excluded_contact_windows: tuple[tuple[int, int], ...] = ()
    contact_proposals: tuple[ContactProposal, ...] | None = None
    timing: dict[str, ContactTiming] = field(default_factory=dict)
    ambiguous_order: frozenset[str] = frozenset()
    dead_ball_windows: tuple[tuple[int, int], ...] = ()
    restart_blockers: tuple[int, ...] = ()
    unadopted_shot_frames: tuple[int, ...] = ()
    ball_out_of_reach: NDArray[np.bool_] | None = None

    def __post_init__(self) -> None:
        if (
            not isfinite(self.source_start_s)
            or not isfinite(self.source_end_s)
            or not 0 <= self.source_start_s < self.source_end_s
        ):
            raise ValueError(f"{self.clip_id}: invalid source-time range")
        keys = [event.source_event_id for event in self.events]
        frames = [event.frame for event in self.events]
        if (
            len(keys) != len(set(keys))
            or frames != sorted(frames)
            or any(frame >= len(self.track.valid) for frame in frames)
        ):
            raise ValueError(f"{self.clip_id}: invalid annotated event timeline")
        cut = self.added_point_boundary
        if cut is not None and not 0 < cut < len(self.track.valid):
            raise ValueError(f"{self.clip_id}: added point boundary outside the clip")
        if (
            self.outcome_edit is not None
            and self.outcome_edit.terminal_event_id not in keys
        ):
            raise ValueError(f"{self.clip_id}: outcome edit has no matching event")
        if any(
            not 0 <= first <= last < len(self.track.valid)
            for first, last in self.excluded_contact_windows
        ):
            raise ValueError(
                f"{self.clip_id}: excluded contact window outside the clip"
            )
        if any(
            not 0 <= frame < len(self.track.valid)
            for frame in (*self.restart_blockers, *self.unadopted_shot_frames)
        ):
            raise ValueError(f"{self.clip_id}: excluded shot outside the clip")

    def roster(self, frame: int) -> CourtRoster | None:
        return next(
            (span for span in self.rosters if span.start <= frame < span.end), None
        )

    def events_in_window(self, start: int, stop: int) -> tuple[GeometryEvent, ...]:
        return tuple(event for event in self.events if start <= event.frame < stop)

    def contact_roster(self, event: GeometryEvent) -> CourtRoster | None:
        timing = self.timing.get(event.source_event_id)
        first, last = (
            timing.admissible if timing is not None else (event.frame, event.frame)
        )
        roster = self.roster(first)
        return roster if roster is not None and last < roster.end else None

    def flight_contact_windows(self) -> tuple[tuple[float, float], ...]:
        """Keep possible contacts across the clip, including anchor times outside a segment."""
        return (
            *self.excluded_contact_windows,
            *(
                (
                    min(event.lower, timing.admissible[0]) - CONTACT_TIME_GUARD_FRAMES,
                    max(event.upper, timing.admissible[1]) + CONTACT_TIME_GUARD_FRAMES,
                )
                for event in self.events
                if (timing := self.timing.get(event.source_event_id)) is not None
            ),
        )


_RESIDUAL_BALL = re.compile(r"残球|フォルト球|旧球|最初の球")
_CONFIRMED_RESTART = re.compile(
    r"(?:第?[2２]サーブ|[2２]本目)[^。]*?(?<!未)確認(?:できる|できた|している|した)?(?=。|$)"
)


def residual_ball_windows(
    intervals: Iterable[dict[str, Any]],
) -> tuple[tuple[int, int], ...]:
    """Read annotation notes that identify the old ball and confirm the retry."""
    return tuple(
        (row["start"], row["end"])
        for row in intervals
        if _RESIDUAL_BALL.search(row["reason"]) and _CONFIRMED_RESTART.search(row["reason"])
    )


def resolve_clip_timing(clip: ClipObservation) -> ClipObservation:
    radius = CONTACT_SEARCH_RADIUS_FRAMES
    proposals = clip.contact_proposals
    if proposals is None:
        proposals = tuple(ContactProposal(event) for event in clip.events)
    timings = contact_timings(clip.track, proposals, radius)
    events = []
    for proposal, timing in zip(proposals, timings, strict=True):
        event = proposal.event
        if timing.measured_frame is None:
            fixed = replace(
                event,
                fractional_frame=None,
                frame_uncertainty=max(radius, event.frame_uncertainty or 0.0),
            )
        else:
            fixed = replace(
                event,
                frame=timing.measured_frame,
                fractional_frame=None,
                frame_uncertainty=CONTACT_TIME_GUARD_FRAMES,
            )
        events.append(fixed)
    events.sort(key=lambda event: (event.frame, event.source_event_id))
    by_id = {timing.source_event_id: timing for timing in timings}
    ambiguous: set[str] = set()
    for first, last in pairwise(events):
        left, right = first.source_event_id, last.source_event_id
        if by_id[left].admissible[1] >= by_id[right].admissible[0]:
            ambiguous.update((left, right))
    return replace(
        clip,
        events=tuple(events),
        contact_proposals=proposals,
        timing=by_id,
        ambiguous_order=frozenset(ambiguous),
    )


def annotation_events(events: Iterable[AnnotatedEvent]) -> tuple[GeometryEvent, ...]:
    """Use adopted contact labels, ignoring exclusion text and old point membership."""
    result = []
    after_let = False
    for event in events:
        if not event.adopted:
            continue
        if event.subtype in SERVE_SUBTYPES:
            after_let = False
        elif event.subtype == "service_let":
            after_let = True
        result.append(
            GeometryEvent(
                event.source_event_id,
                event.frame,
                event.kind,
                event.subtype,
                event.frame_uncertainty,
                event.court_side or 0,
                event.status,
                in_point=not (after_let and event.kind == "bounce"),
            )
        )
    return tuple(result)


def excluded_contact_windows(
    events: Iterable[AnnotatedEvent],
    *,
    num_frames: int,
) -> tuple[tuple[int, int], ...]:
    """Bracket possible excluded contacts whose timing uncertainty is unavailable."""
    boundaries = {0, num_frames - 1}
    excluded = []
    for event in events:
        if event.adopted:
            boundaries.add(event.frame)
        else:
            excluded.append(event.frame)
    return tuple(
        (first, last)
        for first, last in pairwise(sorted(boundaries))
        if any(first <= frame <= last for frame in excluded)
    )


def court_rosters(
    clip_id: str,
    scene: SceneResult,
    sidecars: PlayerIdentitySidecars,
) -> tuple[CourtRoster, ...]:
    """Read the existing S3 court pair assignments from scoped player links."""
    if sidecars.links["source"] == "auto_link":
        identities = auto_link_spans(clip_id, scene, sidecars)
    else:
        if scene.player_track_ids is None:
            raise ValueError(f"{clip_id}: missing observed track IDs")
        identities = sidecar_identity_spans(
            clip_id, scene.num_frames, scene.player_track_ids.tolist(), sidecars
        )
    return tuple(
        CourtRoster(span.start, span.end, span.members(identities))
        for span in stable_court_spans(scene, identities, bridge_short_gaps=True)
        if span.reason is None
    )


def opening_pair_end(
    opening: CourtRoster | None,
    current: CourtRoster | None,
    side: CourtEnd | None,
) -> CourtEnd | None:
    """Identify the end occupied by the same pair at the match opening."""
    if opening is None or current is None or side is None:
        return None
    if current.members == opening.members:
        return side
    if current.members == opening.members[::-1]:
        return side_for_team("B", side)
    return None


def measured_service_court(
    track: BallTrajectory,
    serve: GeometryEvent,
    profile: CourtNetProfile,
) -> ServiceCourt | None:
    # In the server's direction of play, +X is right. Use the whole contact
    # window to avoid assigning a half when ball or event coverage is missing.
    first, last = ceil(serve.lower), floor(serve.upper)
    if serve.court_side == 0 or not 0 <= first <= last < len(track.valid):
        return None
    bounds = slice(first, last + 1)
    if (
        not track.valid[bounds].all()
        or (track.event_coverage is not None and not track.event_coverage[bounds].all())
        or (track.estimated is not None and track.estimated[bounds].any())
    ):
        return None
    x = -serve.court_side * track.positions[bounds, 0]
    if (x > profile.ball_radius_m).all():
        return "right"
    if (x < -profile.ball_radius_m).all():
        return "left"
    return None
