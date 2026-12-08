"""Compare sequence estimators without giving them the scoring references."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
from time import perf_counter
from typing import Any

from src.tennis_scene.analytics.ingest.annotation import SPLITS
from src.tennis_scene.analytics.metrics import TerminalCause
from src.tennis_scene.analytics.point_outcome.score_candidates import CandidateStep
from src.tennis_scene.analytics.point_outcome.scoring import team_for_side
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    ClipPrediction,
    LocalPoint,
    MatchInput,
    MatchPrediction,
    ObservedServe,
    SequenceEdge,
    SequenceEstimator,
    SequenceState,
)
from src.tennis_scene.analytics.point_outcome.sequence.diagnostics import (
    later_observation_diagnostics,
)
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    ClipObservation,
)
from src.tennis_scene.analytics.point_outcome.stored import (
    SERVE_MATCH_WINDOW_S,
    match_serves,
    observed_point_index,
)
from src.utils.tennis_match import MatchState, ServiceCourt, initial_states
from src.utils.tennis_scoring import CourtEnd, ScoreCount, Side

ScoreProjection = tuple[ScoreCount, ScoreCount, Side, Side, bool]


@dataclass(frozen=True, slots=True)
class ReferenceAttempt:
    frame: int | None
    number: int | None
    replay: int | None
    result: str | None
    fault: str | None
    end: CourtEnd | None
    basis: str


@dataclass(frozen=True, slots=True)
class ReferencePoint:
    clip_id: str
    split: str
    start_frame: int | None = None
    terminal_frame: int | None = None
    server_side: CourtEnd | None = None
    service_court: ServiceCourt | None = None
    winner_side: CourtEnd | None = None
    terminal_cause: TerminalCause | None = None
    before: ScoreCount | None = None
    after: ScoreCount | None = None
    server: Side | None = None
    winner: Side | None = None
    game_ended: bool | None = None
    attempts: tuple[ReferenceAttempt, ...] = ()
    provenance: str | None = None
    confidence: str | None = None
    # A reference state for one-step counterfactuals, populated after inference.
    diagnostic_states: tuple[MatchState, ...] = ()
    reference_opening_a_end: CourtEnd | None = None

    def projection(self) -> ScoreProjection | None:
        if (
            self.before is None
            or self.after is None
            or self.server is None
            or self.winner is None
            or self.game_ended is None
        ):
            return None
        return self.before, self.after, self.server, self.winner, self.game_ended


@dataclass(frozen=True, slots=True)
class References:
    points: tuple[ReferencePoint, ...]
    audit: dict[str, Any]


@dataclass(frozen=True, slots=True)
class SourceWindow:
    """An original clip's frame range in a prediction window."""

    clip_id: str
    window: int
    start: int
    stop: int

    def contains(self, frame: int) -> bool:
        return self.start <= frame < self.stop

    def shift_reference(self, ref: ReferencePoint) -> ReferencePoint:
        return replace(
            ref,
            start_frame=None
            if ref.start_frame is None
            else ref.start_frame + self.start,
            terminal_frame=None
            if ref.terminal_frame is None
            else ref.terminal_frame + self.start,
            attempts=tuple(
                replace(attempt, frame=attempt.frame + self.start)
                if attempt.frame is not None
                else attempt
                for attempt in ref.attempts
            ),
        )


def check_source_windows(
    observed: MatchInput,
    references: References,
    windows: tuple[SourceWindow, ...],
) -> None:
    indices = tuple(window.window for window in windows)
    keys = tuple(window.clip_id for window in windows)
    if (
        keys != tuple(ref.clip_id for ref in references.points)
        or len(set(keys)) != len(keys)
        or tuple(dict.fromkeys(indices)) != tuple(range(len(observed.clips)))
        or indices != tuple(sorted(indices))
        or any(
            not 0
            <= window.start
            < window.stop
            <= len(observed.clips[window.window].track.valid)
            for window in windows
        )
        or any(
            left.window == right.window and left.stop > right.start
            for left, right in pairwise(windows)
        )
    ):
        raise ValueError(
            "Source windows must map the original reference chronology once"
        )


@dataclass(frozen=True, slots=True)
class Fact:
    expected: Hashable | None
    candidates: frozenset[Hashable]
    complete: bool = True

    @property
    def confirmed(self) -> bool:
        return self.complete and len(self.candidates) == 1

    @property
    def incorrect(self) -> bool:
        return (
            self.expected is not None
            and self.confirmed
            and self.expected not in self.candidates
        )


def _fact(expected: Hashable | None, predicted: Hashable | None) -> Fact:
    return Fact(expected, frozenset() if predicted is None else frozenset((predicted,)))


def _fraction(num: int, den: int) -> float | None:
    return num / den if den else None


def fact_metrics(facts: Iterable[Fact]) -> dict[str, int | float | None]:
    rows = tuple(facts)
    eligible = [fact for fact in rows if fact.expected is not None]
    decided = [fact for fact in eligible if fact.confirmed]
    correct = sum(fact.expected in fact.candidates for fact in decided)
    wrong = len(decided) - correct
    emitted = sum(fact.confirmed for fact in rows)
    included = sum(fact.expected in fact.candidates for fact in eligible)
    return {
        "population": len(rows),
        "eligible": len(eligible),
        "without_reference": len(rows) - len(eligible),
        "emitted": emitted,
        "with_candidates": sum(bool(fact.candidates) for fact in eligible),
        "decided": len(decided),
        "correct": correct,
        "wrong": wrong,
        "included": included,
        "accuracy": _fraction(correct, len(decided)),
        "coverage": _fraction(len(decided), len(eligible)),
        "output_coverage": _fraction(emitted, len(rows)),
        "false_confirmation_rate": _fraction(wrong, len(decided)),
        "wrong_fraction": _fraction(wrong, len(eligible)),
        "single_correct_rate": _fraction(correct, len(eligible)),
        "candidate_inclusion_rate": _fraction(included, len(eligible)),
    }


def _edge_projection(edge: SequenceEdge) -> ScoreProjection:
    return (
        edge.before.match.count,
        edge.after.match.count,
        edge.server,
        edge.winner,
        edge.game_ended,
    )


def _point_facts(
    ref: ReferencePoint,
    point: LocalPoint | None,
    step: CandidateStep[SequenceEdge],
    opening_ends: set[CourtEnd],
    window: int,
) -> dict[str, Fact]:
    serves = point.serves if point is not None else ()
    first = serves[0] if serves else None
    outcome = point.outcome if point is not None else None
    start = first.frame if first is not None else None
    end = outcome.terminal_frame if outcome is not None else None
    local_team = point.winning_pair_end if point is not None else None
    cause = outcome.terminal_cause if outcome is not None else None
    return {
        "point_start_within_window": _fact(
            None if ref.start_frame is None else True,
            None
            if start is None
            else ref.start_frame is None or abs(start - ref.start_frame) <= window,
        ),
        "point_end_within_window": _fact(
            None if ref.terminal_frame is None else True,
            None
            if end is None
            else ref.terminal_frame is None or abs(end - ref.terminal_frame) <= window,
        ),
        "server_side": _fact(ref.server_side, first.end if first is not None else None),
        "service_court": _fact(
            ref.service_court, first.court if first is not None else None
        ),
        "winner_side": _fact(
            ref.winner_side, outcome.winner_side if outcome is not None else None
        ),
        "winner_team_local": Fact(
            ref.winner,
            frozenset()
            if local_team is None
            else frozenset(
                team_for_side(local_team, opening) for opening in opening_ends
            ),
        ),
        "terminal_cause": _fact(
            ref.terminal_cause, None if cause == "unknown" else cause
        ),
        "winner_team": Fact(
            ref.winner, frozenset(edge.winner for edge in step.transitions)
        ),
        "server_team": Fact(
            ref.server, frozenset(edge.server for edge in step.transitions)
        ),
        "score_before": Fact(
            ref.before, frozenset(edge.before.match.count for edge in step.transitions)
        ),
        "score_after": Fact(
            ref.after, frozenset(edge.after.match.count for edge in step.transitions)
        ),
        "games_before": Fact(
            ref.before.games if ref.before is not None else None,
            frozenset(edge.before.match.count.games for edge in step.transitions),
        ),
        "games_after": Fact(
            ref.after.games if ref.after is not None else None,
            frozenset(edge.after.match.count.games for edge in step.transitions),
        ),
        "game_boundary": Fact(
            ref.game_ended, frozenset(edge.game_ended for edge in step.transitions)
        ),
        "scored_transition": Fact(
            ref.projection(),
            frozenset(_edge_projection(edge) for edge in step.transitions),
        ),
    }


@dataclass(frozen=True, slots=True)
class _AttemptMatch:
    reference: ReferenceAttempt
    facts: dict[str, Fact]


def _attempt_matches(
    ref: ReferencePoint,
    serves: tuple[ObservedServe, ...],
    window: int,
) -> tuple[tuple[_AttemptMatch, ...], int, int]:
    matches = match_serves(
        [attempt.frame for attempt in ref.attempts],
        [serve.frame for serve in serves],
        window,
    )
    rows = []
    for i, attempt in enumerate(ref.attempts):
        serve = serves[matches[i]] if i in matches else None
        pred = serve.attempt if serve is not None else None
        rows.append(
            _AttemptMatch(
                attempt,
                {
                    "number": _fact(
                        attempt.number, pred.serve_number if pred is not None else None
                    ),
                    "replay_index": _fact(
                        attempt.replay, pred.replay_index if pred is not None else None
                    ),
                    "result": _fact(
                        attempt.result,
                        pred.result
                        if pred is not None and pred.result != "unknown"
                        else None,
                    ),
                    "fault_cause": _fact(
                        attempt.fault, pred.fault_cause if pred is not None else None
                    ),
                    "server_side": _fact(
                        attempt.end, serve.end if serve is not None else None
                    ),
                },
            )
        )
    return tuple(rows), len(matches), len(serves)


@dataclass(frozen=True, slots=True)
class EvaluatedPoint:
    reference: ReferencePoint
    prediction: ClipPrediction
    point: LocalPoint | None
    step: CandidateStep[SequenceEdge]
    facts: dict[str, Fact]
    attempts: tuple[_AttemptMatch, ...]
    matched_attempts: int
    predicted_attempts: int
    start_error_frames: int | None
    end_error_frames: int | None
    frames_per_second: float


def _source_prediction(
    clip: ClipObservation, pred: ClipPrediction, source: SourceWindow
) -> tuple[ClipPrediction, tuple[ObservedServe, ...]]:
    # Assign a scored segment once, by its observed opening (or first shot).
    # Attempts are contacts and belong to their own source frames.
    points = []
    indices = []
    attempts: list[ObservedServe] = []
    for i, point in enumerate(pred.points):
        visible_serves = tuple(
            replace(serve, frame=serve.frame - source.start)
            for serve in point.serves
            if source.contains(serve.frame)
        )
        attempts.extend(visible_serves)
        anchor = (
            point.serves[0].frame
            if point.serves
            else next(
                (
                    event.frame
                    for event in clip.events
                    if event.in_point
                    and event.kind == "shot"
                    and point.start <= event.frame < point.end
                ),
                point.start,
            )
        )
        if not source.contains(anchor):
            continue
        outcome = point.outcome
        points.append(
            replace(
                point,
                start=max(point.start, source.start) - source.start,
                end=min(point.end, source.stop) - source.start,
                serves=visible_serves,
                outcome=replace(
                    outcome,
                    terminal_frame=None
                    if outcome.terminal_frame is None
                    else outcome.terminal_frame - source.start,
                    terminal_time_s=None
                    if outcome.terminal_time_s is None
                    else outcome.terminal_time_s - source.start / clip.track.fps,
                ),
            )
        )
        indices.append(i)

    if not pred.points:
        indices.append(0)
    return (
        ClipPrediction(
            source.clip_id,
            tuple(points),
            tuple(pred.steps[i] for i in indices) or (CandidateStep(),),
            tuple(pred.forward_edge_counts[i] for i in indices)
            if pred.forward_edge_counts
            else (),
        ),
        tuple(attempts),
    )


def _evaluate_rows(
    observed: MatchInput,
    prediction: MatchPrediction,
    references: References,
    splits: frozenset[str] | None = None,
    source_windows: tuple[SourceWindow, ...] | None = None,
) -> tuple[EvaluatedPoint, ...]:
    ids = tuple(clip.clip_id for clip in observed.clips)
    if tuple(clip.clip_id for clip in prediction.clips) != ids:
        raise ValueError(
            "Predictions must account for every input clip in source order"
        )
    if source_windows is not None:
        check_source_windows(observed, references, source_windows)
    elif tuple(point.clip_id for point in references.points) != ids:
        raise ValueError("References must account for every input clip in source order")
    opening_ends = {state.team_a_end for state in initial_states(observed.setup)}
    rows = []
    for i, ref in enumerate(references.points):
        if ref.split not in SPLITS:
            raise ValueError(f"{ref.clip_id}: invalid benchmark split")
        if splits is not None and ref.split not in splits:
            continue
        if source_windows is None:
            clip, pred = observed.clips[i], prediction.clips[i]
            serves = tuple(serve for point in pred.points for serve in point.serves)
        else:
            source = source_windows[i]
            clip = observed.clips[source.window]
            pred, serves = _source_prediction(
                clip, prediction.clips[source.window], source
            )
        window = round(SERVE_MATCH_WINDOW_S * clip.track.fps)
        index = observed_point_index(
            ((point.start, point.end - 1) for point in pred.points),
            ref.start_frame,
            ref.terminal_frame,
        )
        point = pred.points[index] if index is not None else None
        step = (
            pred.steps[index]
            if index is not None
            else (pred.steps[0] if not pred.points else CandidateStep())
        )
        attempts, matches, predicted_attempts = _attempt_matches(ref, serves, window)
        start = point.serves[0].frame if point is not None and point.serves else None
        end = point.outcome.terminal_frame if point is not None else None
        rows.append(
            EvaluatedPoint(
                ref,
                pred,
                point,
                step,
                _point_facts(ref, point, step, opening_ends, window),
                attempts,
                matches,
                predicted_attempts,
                None
                if start is None or ref.start_frame is None
                else start - ref.start_frame,
                None
                if end is None or ref.terminal_frame is None
                else end - ref.terminal_frame,
                clip.track.fps,
            )
        )
    return tuple(rows)


def _precision_recall(
    matched: int, predicted: int, expected: int
) -> dict[str, int | float | None]:
    return {
        "matched": matched,
        "predicted": predicted,
        "reference": expected,
        "precision": _fraction(matched, predicted),
        "recall": _fraction(matched, expected),
    }


def _truth_prefix(rows: Sequence[EvaluatedPoint]) -> set[str]:
    reachable: set[SequenceState] | None = None
    matched = set()
    for row in rows:
        truth = row.reference.projection()
        if truth is None or row.point is None or len(row.prediction.points) != 1:
            break
        reachable = {
            edge.after
            for edge in row.step.transitions
            if _edge_projection(edge) == truth
            and (reachable is None or edge.before in reachable)
        }
        if not reachable:
            break
        matched.add(row.reference.clip_id)
    return matched


def _score_progress(
    predictions: Sequence[ClipPrediction],
) -> dict[str, tuple[str, ...]]:
    """Attribute each restart to its stop, retaining stops at the last step."""
    waiting: str | None = None
    stopped = []
    eligible = []
    restarted = []
    resume_clips = []
    timeline = [(clip.clip_id, step) for clip in predictions for step in clip.steps]
    for index, (key, step) in enumerate(timeline):
        if step.transitions and waiting is not None:
            restarted.append(waiting)
            resume_clips.append(key)
            waiting = None
        elif (
            step.hold_reason not in (None, "score_chain_interrupted")
            and waiting is None
        ):
            waiting = key
            stopped.append(key)
            if index + 1 < len(timeline):
                eligible.append(key)
    return {
        "stopped": tuple(stopped),
        "resume_eligible": tuple(sorted(eligible)),
        "restarted": tuple(restarted),
        "resume_clips": tuple(resume_clips),
    }


def _group(
    rows: Sequence[EvaluatedPoint],
    truth_prefix: set[str],
    progress: dict[str, tuple[str, ...]],
) -> dict[str, Any]:
    facts = (
        {key: fact_metrics(row.facts[key] for row in rows) for key in rows[0].facts}
        if rows
        else {}
    )
    attempts = tuple(attempt for row in rows for attempt in row.attempts)
    with_point_reference = [
        row
        for row in rows
        if row.reference.start_frame is not None
        or row.reference.terminal_frame is not None
    ]
    expected_games = sum(row.reference.game_ended is True for row in rows)
    predicted_games = sum(
        {edge.game_ended for edge in step.transitions} == {True}
        for row in rows
        if row.prediction.points and row.reference.game_ended is not None
        for step in row.prediction.steps
    )
    true_games = sum(
        row.reference.game_ended is True
        and row.facts["game_boundary"].candidates == {True}
        for row in rows
    )
    score_steps = tuple(step for row in rows for step in row.prediction.steps)
    after_counts = [step.following for step in score_steps]
    true_scores = sum(row.reference.projection() is not None for row in rows)
    prefix = sum(row.reference.clip_id in truth_prefix for row in rows)
    keys = {row.reference.clip_id for row in rows}
    stop = {
        key: sum(clip_id in keys for clip_id in clips)
        for key, clips in progress.items()
    }
    interrupted = sum(
        step.hold_reason == "score_chain_interrupted" for step in score_steps
    )
    local_seconds = [
        row.prediction.local_seconds
        for row in rows
        if row.prediction.local_seconds is not None
    ]
    return {
        "clips": len(rows),
        "facts": facts,
        "local_seconds": sum(local_seconds) if local_seconds else None,
        "point_holds": dict(
            Counter(
                point.outcome.hold_reason
                for row in rows
                for point in row.prediction.points
                if point.outcome.hold_reason
            )
        ),
        "extra_point_candidates": sum(
            max(0, len(row.prediction.points) - 1) for row in with_point_reference
        ),
        "point_detection": _precision_recall(
            sum(row.point is not None for row in with_point_reference),
            sum(len(row.prediction.points) for row in with_point_reference),
            len(with_point_reference),
        ),
        "game_boundaries": _precision_recall(
            true_games, predicted_games, expected_games
        ),
        "high_confidence_terminal_cause": fact_metrics(
            row.facts["terminal_cause"]
            for row in rows
            if row.reference.confidence == "high"
        ),
        "serve_detections": _precision_recall(
            sum(row.matched_attempts for row in rows),
            sum(row.predicted_attempts for row in rows),
            sum(attempt.reference.frame is not None for attempt in attempts),
        ),
        "serve_attempts": {
            key: fact_metrics(attempt.facts[key] for attempt in attempts)
            for key in attempts[0].facts
        }
        if attempts
        else {},
        "serve_result_by_basis": {
            basis: fact_metrics(
                attempt.facts["result"]
                for attempt in attempts
                if attempt.reference.basis == basis
            )
            for basis in sorted({attempt.reference.basis for attempt in attempts})
        },
        "true_prefix": {
            "included": prefix,
            "reference": true_scores,
            "rate": _fraction(prefix, true_scores),
        },
        "ledger": {
            **stop,
            "steps": len(score_steps),
            "advanced": sum(bool(step.transitions) for step in score_steps),
            "interrupted": interrupted,
            "interrupted_rate": _fraction(interrupted, len(score_steps)),
            "interrupted_clips": sum(
                any(
                    step.hold_reason == "score_chain_interrupted"
                    for step in row.prediction.steps
                )
                for row in rows
            ),
            "stop_rate": _fraction(stop["stopped"], len(score_steps)),
            "resume_rate": _fraction(stop["restarted"], stop["resume_eligible"]),
            "reasons": dict(
                Counter(step.hold_reason for step in score_steps if step.hold_reason)
            ),
            "incoming_peak": max((step.incoming for step in score_steps), default=0),
            "outgoing_peak": max(after_counts, default=0),
            "outgoing_total": sum(after_counts),
            "retained_edges": sum(len(step.transitions) for step in score_steps),
            "pruned_points_in_prefix": sum(
                forward > len(step.transitions)
                for row in rows
                if row.prediction.forward_edge_counts
                for forward, step in zip(
                    row.prediction.forward_edge_counts,
                    row.prediction.steps,
                    strict=True,
                )
            ),
        },
    }


def _row_record(row: EvaluatedPoint) -> dict[str, Any]:
    point, reference = row.point, row.reference
    holds = [
        item.outcome.hold_reason
        for item in row.prediction.points
        if item.outcome.hold_reason
    ]
    return {
        "clip_id": reference.clip_id,
        "split": reference.split,
        "predicted_points": len(row.prediction.points),
        "matched_point": point is not None,
        "matched_attempts": row.matched_attempts,
        "start_error_frames": row.start_error_frames,
        "end_error_frames": row.end_error_frames,
        "fps": row.frames_per_second,
        "point_holds": holds,
        "score_holds": [
            step.hold_reason for step in row.prediction.steps if step.hold_reason
        ],
        "reference_provenance": reference.provenance,
        "reference_confidence": reference.confidence,
        "wrong": [name for name, fact in row.facts.items() if fact.incorrect],
        "wrong_attempts": dict(
            Counter(
                name
                for attempt in row.attempts
                for name, fact in attempt.facts.items()
                if fact.incorrect
            )
        ),
        "scored_transition_candidates": len(row.facts["scored_transition"].candidates),
        "score_after_candidates": len(row.facts["score_after"].candidates),
        "score_after_included": reference.after in row.facts["score_after"].candidates,
        "score_after_unique": len(row.facts["score_after"].candidates) == 1,
        "winner_side_held": len(row.facts["winner_side"].candidates) != 1,
        "winner_side_correct": row.facts["winner_side"].candidates
        == {reference.winner_side},
        "score_edges": len(row.step.transitions),
        "score_steps": [
            {
                "incoming": step.incoming,
                "matching": step.matching,
                "outgoing": step.following,
                "retained": len(step.transitions),
            }
            for step in row.prediction.steps
        ],
        "forward_edges": row.prediction.forward_edge_counts,
        "points": [asdict(point) for point in row.prediction.points],
        "reference": {
            "point_start": reference.start_frame,
            "point_end": reference.terminal_frame,
            "winner_side": reference.winner_side,
            "terminal_cause": reference.terminal_cause,
        },
        "reference_transition_included": reference.projection()
        in row.facts["scored_transition"].candidates,
    }


def evaluate_sequence(
    estimator: SequenceEstimator,
    observed: MatchInput,
    load_references: Callable[[], References],
    *,
    splits: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Infer first, then open the references and score the fixed chronology."""
    started = perf_counter()
    prediction = estimator(observed)
    inference_seconds = perf_counter() - started
    references = load_references()
    report = evaluate_prediction(observed, prediction, references, splits=splits)
    report["timing"]["inference_seconds"] = inference_seconds
    return report


def evaluate_prediction(
    observed: MatchInput,
    prediction: MatchPrediction,
    references: References,
    *,
    splits: frozenset[str] | None = None,
    source_windows: tuple[SourceWindow, ...] | None = None,
    include_attempt_errors: bool = False,
) -> dict[str, Any]:
    rows = _evaluate_rows(observed, prediction, references, splits, source_windows)
    truth_prefix = _truth_prefix(rows) if splits is None else set()
    progress = _score_progress(
        prediction.clips
        if source_windows is None
        else tuple(
            _source_prediction(
                observed.clips[source.window], prediction.clips[source.window], source
            )[0]
            for source in source_windows
        )
    )
    groups = {"overall": _group(rows, truth_prefix, progress)}
    groups.update(
        {
            split: _group(
                tuple(row for row in rows if row.reference.split == split),
                truth_prefix,
                progress,
            )
            for split in SPLITS
            if splits is None or split in splits
        }
    )
    if splits is not None:
        for group in groups.values():
            del group["true_prefix"]
    return {
        "timing": {
            "local_seconds": prediction.local_seconds,
            "score_seconds": prediction.score_seconds,
        },
        "groups": groups,
        **(
            {
                "reference_audit": references.audit,
                "whole_score_path_included": len(truth_prefix) == len(rows),
                "diagnostics": later_observation_diagnostics(observed.setup, rows),
            }
            if splits is None
            else {}
        ),
        "rows": [
            {
                **_row_record(row),
                **(
                    {
                        "wrong_attempt_rows": [
                            [i, name]
                            for i, attempt in enumerate(row.attempts)
                            for name, fact in attempt.facts.items()
                            if fact.incorrect
                        ]
                    }
                    if include_attempt_errors
                    else {}
                ),
            }
            for row in rows
        ],
    }
