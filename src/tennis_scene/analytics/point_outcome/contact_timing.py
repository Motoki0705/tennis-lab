"""Represent contact hypotheses and remeasure their times on covered 3D."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import ceil, floor
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.geometry import BallTrajectory, GeometryEvent
from src.tennis_scene.ball_events.rules import (
    EVENT_KINDS,
    BallEvent,
    analyze_ball_events,
)

# Upper 95% clip-bootstrap bound on the p95 absolute timing residual on V6 train.
CALIBRATED_CONTACT_RADIUS = 3
CONTACT_TIME_ORDER_UNRESOLVED = "contact_time_order_unresolved"
# Free-flight bound for a short unmeasured tail, allowing twice gravity for
# downward acceleration. Crossing another contact window voids the bound.
MAX_VERTICAL_DECELERATION_MPS2 = 2 * 9.81
MeasurementMethod = Literal[
    "measured_window", "measured_bounce_before_gap", "distinct_measured_contacts"
]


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
    measurement_method: MeasurementMethod | None = None

    @property
    def admissible(self) -> tuple[int, int]:
        if self.measured_frame is None:
            return self.first_frame, self.last_frame
        return self.measured_frame, self.measured_frame


def _window(event: GeometryEvent, radius: int) -> tuple[int, int]:
    return min(event.frame - radius, ceil(event.lower)), max(
        event.frame + radius, floor(event.upper)
    )


def _ascending_bounce_before_gap(
    track: BallTrajectory,
    measured: NDArray[np.bool_],
    event: GeometryEvent,
    candidate: BallEvent,
    first: int,
    last: int,
    other_windows: Sequence[tuple[str, int, int]],
) -> bool:
    """Recognize an already measured bounce before a short gap on its ascent."""
    frame: int = candidate.frame
    if event.kind != "bounce" or candidate.kind != "bounce" or not 0 < frame < last:
        return False
    after = frame + 1
    if not measured[min(first, frame - 1) : after + 1].all():
        return False
    gaps = np.flatnonzero(~measured[after + 1 : last + 1])
    if not gaps.size:
        return False
    first_gap = after + 1 + int(gaps[0])
    if measured[first_gap : last + 1].any() or any(
        source_id != event.source_event_id and start <= last and stop >= first_gap
        for source_id, start, stop in other_windows
    ):
        return False
    fps = float(track.fps)
    rise_mps = float(track.positions[after, 2] - track.positions[frame, 2]) * fps
    # The measured secant gives an average rising speed. Account for
    # deceleration over its entire span as well as over the remaining tail.
    return rise_mps > MAX_VERTICAL_DECELERATION_MPS2 * (last - frame) / fps


def _separate_known_contacts(
    rows: Sequence[ContactTiming],
    ambiguous: dict[str, tuple[str, tuple[BallEvent, ...]]],
) -> tuple[ContactTiming, ...]:
    """Use an independent assignment to exclude a different-kind neighbor."""
    uses = Counter(row.measured_frame for row in rows if row.measured_frame is not None)
    reserved = {frame for frame, count in uses.items() if count == 1}
    separated = []
    for row in rows:
        disputed = ambiguous.get(row.source_event_id)
        if disputed is not None:
            kind, candidates = disputed
            remaining = [
                candidate
                for candidate in candidates
                if candidate.kind == kind or candidate.frame not in reserved
            ]
            if (
                len(remaining) == 1
                and remaining[0].kind == kind
                and remaining[0].frame not in reserved
                and abs(remaining[0].frame - row.nominal_frame) <= row.radius_frames
            ):
                row = replace(
                    row,
                    measured_frame=remaining[0].frame,
                    hold_reason=None,
                    measurement_method="distinct_measured_contacts",
                )
        separated.append(row)
    return tuple(separated)


def contact_timings(
    track: BallTrajectory,
    proposals: Sequence[ContactProposal],
    radius: int,
) -> tuple[ContactTiming, ...]:
    """Resolve contact times using an injective, same-kind 3D match."""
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
    windows = [
        (proposal.event.source_event_id, *_window(proposal.event, radius))
        for proposal in proposals
    ]
    ambiguous: dict[str, tuple[str, tuple[BallEvent, ...]]] = {}
    rows = []
    for proposal, (_, first, last) in zip(proposals, windows, strict=True):
        event = proposal.event
        matches = tuple(item for item in contacts if first <= item.frame <= last)
        covered = 0 <= first <= last < len(measured)
        complete = covered and bool(measured[first : last + 1].all())
        frame = None
        method: MeasurementMethod | None = None
        if event.kind not in EVENT_KINDS:
            reason = "contact_kind_unresolved"
        elif not complete and not (
            covered
            and len(matches) == 1
            and _ascending_bounce_before_gap(
                track, measured, event, matches[0], first, last, windows
            )
        ):
            reason = "contact_time_window_unmeasured"
        elif not matches:
            reason = "contact_time_discontinuity_unobserved"
        elif len(matches) > 1:
            reason = "contact_time_multiple_discontinuities"
            ambiguous[event.source_event_id] = (event.kind, matches)
        elif matches[0].kind != event.kind:
            reason = "contact_time_kind_mismatch"
        elif abs(matches[0].frame - event.frame) > radius:
            reason = "contact_time_outside_radius"
        else:
            frame, reason = matches[0].frame, None
            method = "measured_window" if complete else "measured_bounce_before_gap"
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
                method,
            )
        )
    separated = _separate_known_contacts(rows, ambiguous)
    uses = Counter(
        row.measured_frame for row in separated if row.measured_frame is not None
    )
    return tuple(
        replace(
            row,
            measured_frame=None,
            hold_reason="contact_time_shared_discontinuity",
            measurement_method=None,
        )
        if row.measured_frame is not None and uses[row.measured_frame] > 1
        else row
        for row in separated
    )
