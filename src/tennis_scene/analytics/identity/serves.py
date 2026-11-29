"""Construct serve attempts from confirmed point context and annotated events."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.v4_reader import SERVE_SUBTYPES

if TYPE_CHECKING:
    from src.tennis_scene.analytics.ingest.supplement import ManualServe

ATTEMPT_VERSION = "s3_serve_attempts.v2"
ATTEMPT_VERSIONS = {"s3_serve_attempts.v1", ATTEMPT_VERSION}
ATTEMPT_SOURCE = "derived_v4_score"


@dataclass(frozen=True)
class ServeEvent:
    id: int
    source_event_id: str
    frame: int
    kind: str
    subtype: str | None
    status: str | None
    court_side: int | None
    dead_ball: bool = False


@dataclass(frozen=True)
class Observation:
    serve: ServeEvent
    result: str = "unknown"
    result_reason: str = "outcome_not_annotated"
    outcome: ServeEvent | None = None
    bounce: ServeEvent | None = None

    @property
    def evidence_ids(self) -> list[int]:
        return [
            event.id
            for event in (self.serve, self.bounce, self.outcome)
            if event is not None
        ]


def _observe(
    serve: ServeEvent,
    following: list[ServeEvent],
    coverage: NDArray[np.bool_],
) -> Observation:
    if serve.status != "certain":
        return Observation(serve, result_reason="serve_not_certain")
    bounces = []
    for event in following:
        if event.dead_ball:
            continue
        if event.kind == "bounce":
            bounces.append(event)
            continue
        if event.subtype == "net_in":
            continue
        if (
            serve.frame >= event.frame
            or event.status != "certain"
            or not coverage[serve.frame : event.frame + 1].all()
        ):
            return Observation(
                serve, result_reason="outcome_gap_or_uncertain", outcome=event
            )
        if event.subtype in ("net_fault", "service_let") and not bounces:
            result = "fault" if event.subtype == "net_fault" else "let"
            return Observation(serve, result, event.subtype, outcome=event)
        if (
            event.kind == "shot"
            and serve.court_side in (-1, 1)
            and event.court_side == -serve.court_side
            and len(bounces) == 1
            and bounces[0].status == "certain"
            and serve.frame < bounces[0].frame < event.frame
        ):
            return Observation(
                serve, "in", "certain_in_point_return", event, bounces[0]
            )
        return Observation(
            serve, result_reason="legal_serve_not_established", outcome=event
        )
    return Observation(serve)


@dataclass(frozen=True)
class Transition:
    kind: str
    continuous: bool = False
    interruptions: tuple[int, ...] = ()


def _transition(
    old: Observation,
    new: Observation,
    coverage: NDArray[np.bool_],
    between: list[ServeEvent],
) -> Transition:
    if old.outcome is None or old.outcome.frame >= new.serve.frame:
        return Transition("unknown")
    restart = old.result in ("fault", "let")
    if restart or old.result == "unknown":
        interruptions = tuple(
            event.id
            for event in between
            if event.frame >= old.outcome.frame
            and not (
                event.dead_ball
                or (restart and event.id == old.outcome.id)
                or (restart and event.kind == "bounce" and event.status == "certain")
            )
        )
        if interruptions:
            return Transition("unknown", interruptions=interruptions)
    if (
        new.serve.status != "certain"
        or old.serve.court_side not in (-1, 1)
        or old.serve.court_side != new.serve.court_side
    ):
        return Transition("unknown")
    continuous = bool(coverage[old.outcome.frame : new.serve.frame + 1].all())
    if old.result == "fault" or (old.result == "let" and continuous):
        return Transition(old.result, continuous)
    return Transition("unknown")


def _numberings(
    length: int,
    known_start: bool,
    transitions: list[Transition],
    reviews: list[ManualServe | None],
) -> list[tuple[int, ...]]:
    # A serve number can change at most once within one confirmed point.
    options = {
        "fault": {(1, 2)},
        "let": {(1, 1), (2, 2)},
        "unknown": {(1, 1), (1, 2), (2, 2)},
    }
    numberings = []
    for switch in range(int(known_start), length + 1):
        numbers = (1,) * switch + (2,) * (length - switch)
        if all(
            review is None or review.serve_number in (None, number)
            for review, number in zip(reviews, numbers, strict=True)
        ) and all(
            states in options[transition.kind]
            for states, transition in zip(pairwise(numbers), transitions, strict=True)
        ):
            numberings.append(numbers)
    return numberings


def derive_serve_attempts(
    events: list[ServeEvent],
    coverage: NDArray[np.bool_],
    *,
    known_start_frame: int | None,
    receiver_won: bool,
    terminal_cause: str,
    reviews: Mapping[int, ManualServe] | None = None,
) -> list[dict[str, Any]]:
    """Derive rows for the observed attempts of one confirmed clip-local point."""
    serve_indexes = [
        index
        for index, event in enumerate(events)
        if not event.dead_ball and event.subtype in SERVE_SUBTYPES
    ]
    if not serve_indexes:
        return []
    observations = [
        _observe(events[first], events[first + 1 : stop], coverage)
        for first, stop in pairwise([*serve_indexes, len(events)])
    ]
    reviewed = [(reviews or {}).get(item.serve.id) for item in observations]
    sequence = [
        replace(
            item,
            result=review.result,
            outcome=item.outcome if item.result == review.result else item.serve,
        )
        if review is not None and review.result != "unknown"
        else item
        for item, review in zip(observations, reviewed, strict=True)
    ]
    prefix = [event for event in events[: serve_indexes[0]] if not event.dead_ball]
    first = observations[0].serve
    known_start = (
        known_start_frame is not None
        and 0 <= known_start_frame <= first.frame
        and not prefix
        and first.status == "certain"
        and bool(coverage[known_start_frame : first.frame + 1].all())
    )
    transitions = [
        _transition(old, new, coverage, events[left + 1 : right])
        for (old, new), (left, right) in zip(
            pairwise(sequence), pairwise(serve_indexes), strict=True
        )
    ]
    connected = next(
        (i + 1 for i, transition in enumerate(transitions) if transition.interruptions),
        len(observations),
    )
    possible = _numberings(
        connected, known_start, transitions[: connected - 1], reviewed[:connected]
    )
    numbers = (
        [
            states[0]
            if len(set(states)) == 1 and observation.serve.status == "certain"
            else None
            for observation, states in zip(
                observations[:connected], zip(*possible, strict=True), strict=True
            )
        ]
        if possible
        else [None] * connected
    ) + [None] * (len(observations) - connected)

    conflict = None
    sides = {
        item.serve.court_side for item in observations if item.serve.status == "certain"
    } - {0, None}
    if any(event.kind == "shot" for event in prefix) or any(
        item.result == "in" for item in sequence[:-1]
    ):
        conflict = "serve_after_live_play"
    elif not possible or len(sides) > 1:
        conflict = "contradictory_serve_sequence"
    elif (
        numbers[-1] == 2
        and sequence[-1].result == "fault"
        and (not receiver_won or terminal_cause not in ("unknown", "double_fault"))
    ) or (
        terminal_cause == "double_fault"
        and any(item.result == "in" for item in sequence)
    ):
        conflict = "serve_conflicts_with_confirmed_point"

    replay = 0 if known_start else None
    rows = []
    for i, (item, number, review) in enumerate(
        zip(observations, numbers, reviewed, strict=True)
    ):
        interruptions: tuple[int, ...] = ()
        if i:
            transition = transitions[i - 1]
            interruptions = transition.interruptions
            if i >= connected:
                replay = None
            elif transition.kind == "fault" and transition.continuous:
                replay = 0
            elif transition.kind == "let" and replay is not None:
                replay += 1
            else:
                replay = None
        if review is not None and review.replay_index is not None:
            replay = review.replay_index
        if conflict:
            item = replace(item, result="unknown", result_reason=conflict)
            number, replay = None, None
        context_reason = conflict or (
            "serve_restart_interrupted" if i >= connected else None
        )
        rows.append(
            {
                "ball_event_id": item.serve.id,
                "attempt_index": i,
                "serve_number": number,
                "replay_index": replay,
                "result": item.result,
                "fault_cause": "net_fault" if item.result == "fault" else None,
                "source_kind": ATTEMPT_SOURCE,
                "evidence_json": {
                    "definition_version": ATTEMPT_VERSION,
                    "source_event_id": item.serve.source_event_id,
                    "evidence_ball_event_ids": item.evidence_ids,
                    "result_reason": item.result_reason,
                    "point_context_reason": context_reason,
                    "restart_interrupting_ball_event_ids": list(interruptions),
                    "number_reason": context_reason
                    or (
                        "initial_or_transition_unconfirmed"
                        if number is None
                        else "manual_serve_transition"
                        if any(review is not None for review in reviewed[:connected])
                        else "confirmed_start_and_transitions"
                        if known_start
                        else "observed_fault_transition"
                    ),
                    "replay_reason": context_reason
                    or ("replay_history_unconfirmed" if replay is None else None),
                    "start_frame_confirmed": known_start_frame if known_start else None,
                },
            }
        )
    return rows
