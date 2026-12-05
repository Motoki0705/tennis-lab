"""Inputs and outputs shared by match sequence estimators and the evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from src.tennis_scene.analytics.point_outcome.auto_point import (
    BOUNDARY_KINDS,
    BoundaryKind,
)
from src.tennis_scene.analytics.point_outcome.rules import (
    DETAILED_ANNOTATIONS,
    PointOutcome,
    ServeAttempt,
)
from src.tennis_scene.analytics.point_outcome.score_candidates import CandidateStep
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    ClipObservation,
)
from src.tennis_scene.analytics.profiles import CourtNetProfile
from src.utils.tennis_match import MatchSetup, MatchState, ServiceCourt
from src.utils.tennis_scoring import CourtEnd, Side

TerminalMode = Literal["unconstrained", "match_complete"]
TERMINAL_MODES: tuple[TerminalMode, ...] = ("unconstrained", "match_complete")
ClipPolicy = Literal["variable_points", "one_point_per_clip"]
CLIP_POLICIES: tuple[ClipPolicy, ...] = ("variable_points", "one_point_per_clip")


@dataclass(frozen=True, slots=True)
class MatchInput:
    setup: MatchSetup
    profile: CourtNetProfile
    clips: tuple[ClipObservation, ...]
    boundaries: BoundaryKind
    condition: Literal["detailed_annotations"] = DETAILED_ANNOTATIONS
    contact_time_radius: int | None = None
    detailed_service_line: bool = True

    def __post_init__(self) -> None:
        if (
            self.condition != DETAILED_ANNOTATIONS
            or self.boundaries not in BOUNDARY_KINDS
        ):
            raise ValueError(
                "Unknown annotated sequence input condition or point boundary policy"
            )
        if self.setup.rules.sport != self.profile.sport_type:
            raise ValueError("Court profile sport must match the competition rules")
        radius = self.contact_time_radius
        if radius is not None and (type(radius) is not int or radius < 1):
            raise ValueError("Contact timing needs a positive integer radius in frames")
        times = [
            (clip.source_start_s, clip.source_end_s, clip.clip_id)
            for clip in self.clips
        ]
        if (
            not times
            or times != sorted(times)
            or len({time[2] for time in times}) != len(times)
        ):
            raise ValueError(
                "Supply a non-empty, chronological match with unique clip IDs"
            )


@dataclass(frozen=True, slots=True)
class ObservedServe:
    frame: int
    end: CourtEnd | None
    court: ServiceCourt | None
    attempt: ServeAttempt
    opening_pair_end: CourtEnd | None = None
    timing_hold_reason: str | None = None
    possible_frames: tuple[int, int] | None = None

    @property
    def time_bounds(self) -> tuple[int, int]:
        return self.possible_frames or (self.frame, self.frame)


@dataclass(frozen=True, slots=True)
class LocalPoint:
    start: int
    end: int
    outcome: PointOutcome
    serves: tuple[ObservedServe, ...] = ()
    winning_pair_end: CourtEnd | None = None
    merged_segments: int = 1


@dataclass(frozen=True, slots=True)
class SequenceState:
    match: MatchState
    opening_a_end: CourtEnd


@dataclass(frozen=True, slots=True)
class SequenceEdge:
    before: SequenceState
    after: SequenceState
    server: Side
    winner: Side
    game_ended: bool


@dataclass(frozen=True, slots=True)
class ClipPrediction:
    clip_id: str
    points: tuple[LocalPoint, ...]
    # An empty clip still has one ledger slot, so a missing point can stop a run.
    steps: tuple[CandidateStep[SequenceEdge], ...]
    forward_edge_counts: tuple[int, ...] = ()
    local_seconds: float | None = None

    def __post_init__(self) -> None:
        if len(self.steps) != max(1, len(self.points)):
            raise ValueError(
                f"{self.clip_id}: supply one score step per point or empty clip"
            )
        if self.forward_edge_counts and len(self.forward_edge_counts) != len(
            self.steps
        ):
            raise ValueError(
                f"{self.clip_id}: forward counts must align with score steps"
            )


@dataclass(frozen=True, slots=True)
class MatchPrediction:
    clips: tuple[ClipPrediction, ...]
    local_seconds: float | None = None
    score_seconds: float | None = None


class SequenceEstimator(Protocol):
    def __call__(self, observed: MatchInput, /) -> MatchPrediction: ...
