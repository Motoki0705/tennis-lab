"""Represent contact hypotheses and remeasure their times on covered 3D."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import ceil, floor

import numpy as np

from src.tennis_scene.analytics.geometry import BallTrajectory, GeometryEvent
from src.tennis_scene.ball_events.rules import (
    DEFAULT_THRESHOLDS,
    EVENT_KINDS,
    analyze_ball_events,
)

# Upper 95% clip-bootstrap bound on the p95 absolute timing residual on V6 train.
CALIBRATED_CONTACT_RADIUS = 3
CONTACT_TIME_ORDER_UNRESOLVED = "contact_time_order_unresolved"


@dataclass(frozen=True, slots=True)
class ContactProposal:
    event: GeometryEvent
    exact_supported: bool | None = None
    exact_flags: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ContactTiming:
    source_event_id: str
    nominal_frame: int
    first_frame: int
    last_frame: int
    radius_frames: int
    measured_frame: int | None
    hold_reason: str | None
    exact_supported: bool | None
    exact_flags: tuple[str, ...]

    @property
    def admissible(self) -> tuple[int, int]:
        if self.measured_frame is None:
            return self.first_frame, self.last_frame
        return self.measured_frame, self.measured_frame


def contact_timings(
    track: BallTrajectory,
    proposals: Sequence[ContactProposal],
    radius: int,
) -> tuple[ContactTiming, ...]:
    """Use whole, measured windows and an injective, same-kind 3D match."""
    if type(radius) is not int or radius < 1:
        raise ValueError("Contact timing needs a positive integer radius in frames")
    if not proposals:
        return ()
    measured = track.valid.copy()
    if track.event_coverage is not None:
        measured &= track.event_coverage
    if track.estimated is not None:
        measured &= ~track.estimated
    observed, _ = analyze_ball_events(
        np.asarray(track.positions, dtype=np.float32), measured, track.fps
    )
    contacts = [event for event in observed if "spans_ball_gap" not in event.flags]
    support = max(1, round(track.fps * DEFAULT_THRESHOLDS.velocity_window_s))
    rows = []
    for proposal in proposals:
        event = proposal.event
        first = min(event.frame - radius, ceil(event.lower))
        last = max(event.frame + radius, floor(event.upper))
        left, right = first - support, last + support
        frame = None
        if event.kind not in EVENT_KINDS:
            reason = "contact_kind_unresolved"
        elif (
            not 0 <= left <= right < len(measured)
            or not measured[left : right + 1].all()
        ):
            reason = "contact_time_window_unmeasured"
        else:
            matches = [item for item in contacts if first <= item.frame <= last]
            if not matches:
                reason = "contact_time_discontinuity_unobserved"
            elif len(matches) > 1:
                reason = "contact_time_multiple_discontinuities"
            elif matches[0].kind != event.kind:
                reason = "contact_time_kind_mismatch"
            elif abs(matches[0].frame - event.frame) > radius:
                reason = "contact_time_outside_radius"
            else:
                frame, reason = matches[0].frame, None
        rows.append(
            ContactTiming(
                event.source_event_id,
                event.frame,
                first,
                last,
                radius,
                frame,
                reason,
                proposal.exact_supported,
                proposal.exact_flags,
            )
        )
    uses = Counter(row.measured_frame for row in rows if row.measured_frame is not None)
    return tuple(
        replace(
            row, measured_frame=None, hold_reason="contact_time_shared_discontinuity"
        )
        if row.measured_frame is not None and uses[row.measured_frame] > 1
        else row
        for row in rows
    )
