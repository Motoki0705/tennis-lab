"""Score the point predictions that an Auto ingest persisted.

The evaluator reads the scope a statistics generation reads, rebuilds each
stored rule outcome and scores winners, causes, terminal times and score
chains with :func:`evaluate`. It adds the facts that only the stored stream
has: point boundaries, matched serve attempts and the scoring teams mapped
from court sides. References come from the confirmed score ledger and terminal
GT; they are read only here, after inference.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from src.tennis_scene.analytics.ingest.score_adapter import (
    POINT_KEY,
    ScoredClip,
    ScoredVideo,
)
from src.tennis_scene.analytics.input_policy import InputPolicy, validate_inputs
from src.tennis_scene.analytics.outcome_gt.serve_evidence import (
    ServeEvidence,
    ServeObservations,
    classify_serve_attempts,
)
from src.tennis_scene.analytics.point_outcome.auto_point import (
    BOUNDARY_KINDS,
    BoundaryKind,
    stored_outcome,
)
from src.tennis_scene.analytics.point_outcome.evaluation import (
    Prediction,
    _absolute_quantiles,
    _accuracy,
    _confusion,
    _ratio,
    evaluate,
    outcome_statistics,
    point_eligibility,
)
from src.tennis_scene.analytics.point_outcome.ground_truth import (
    GroundTruth,
    GroundTruthAttempt,
    scored_clip_timeline,
)
from src.tennis_scene.analytics.point_outcome.rules import (
    SERVE_RESTART_GAP_S,
    AttemptResult,
    PointOutcome,
    ServeAttempt,
)

SPLITS = ("train", "val", "test")
# Consecutive rule attempts are at least the restart gap apart, so a window
# of half the gap pairs each reference serve with at most one detection.
SERVE_MATCH_WINDOW_S = SERVE_RESTART_GAP_S / 2
_LABELS: tuple[AttemptResult, ...] = ("in", "fault", "let")
Rows = Mapping[str, Sequence[dict[str, Any]]]


@dataclass(frozen=True, slots=True)
class PersistedAttempt:
    frame: int
    attempt: ServeAttempt


@dataclass(frozen=True, slots=True)
class PersistedPoint:
    point_key: str
    match_point_key: str | None
    start_frame: int
    end_frame: int
    segment: dict[str, Any]
    outcome: PointOutcome
    attempts: tuple[PersistedAttempt, ...]
    server_team: str | None
    winner_team: str | None
    server_team_missing_reason: str | None
    winner_team_missing_reason: str | None
    estimator_version: str
    input_sha256: str
    provenance: dict[str, Any]

    def contains(self, frame: int) -> bool:
        return self.start_frame <= frame <= self.end_frame


@dataclass(frozen=True, slots=True)
class PersistedClip:
    clip_id: str
    split: str
    fps: float
    num_frames: int
    missing_reason: str | None
    points: tuple[PersistedPoint, ...]


@dataclass(frozen=True, slots=True)
class PersistedRun:
    ingest_run_id: int
    manifest_sha256: str
    boundaries: BoundaryKind
    point_inference: dict[str, Any]
    clips: dict[str, PersistedClip]


def _attempts(
    outcome: PointOutcome,
    rows: Sequence[Mapping[str, Any]],
    frames: Mapping[int, int],
) -> tuple[PersistedAttempt, ...]:
    rows = sorted(rows, key=lambda row: row["attempt_index"])
    return tuple(
        PersistedAttempt(frames[row["ball_event_id"]], attempt)
        for row, attempt in zip(rows, outcome.serve_attempts, strict=True)
    )


def read_persisted_run(records: Rows) -> PersistedRun:
    """Read the stored rule points of one GT-free Auto ingest."""
    [run] = records["ingest_runs"]
    summary = run["summary_json"]
    inference = summary.get("point_inference")
    if summary.get("input_mode") != "auto" or inference is None:
        raise ValueError("Stored point evaluation requires an Auto ingest")
    if inference["missing_reason"] is not None:
        raise ValueError(
            f"The Auto ingest has no point inference: {inference['missing_reason']}"
        )
    boundaries = inference["boundaries"]
    if (
        boundaries not in BOUNDARY_KINDS
        or (boundaries == "oracle_clip") != summary["oracle_clip_boundaries"]
    ):
        raise ValueError("Point boundaries disagree with the ingest provenance")
    validate_inputs(
        records,
        InputPolicy.for_mode(
            "auto",
            event_source=summary["event_source"],
            oracle=summary["oracle_clip_boundaries"],
        ),
    )
    predictions = {row["id"]: row for row in records["point_outcome_predictions"]}
    frames = {row["id"]: row["frame"] for row in records["ball_events"]}
    attempts: dict[int, list[Mapping[str, Any]]] = {}
    for row in records["serve_attempts"]:
        attempts.setdefault(row["point_id"], []).append(row)
    by_clip: dict[int, list[PersistedPoint]] = {}
    for point in sorted(records["points"], key=lambda row: row["start_frame"]):
        prediction = predictions.get(point["outcome_prediction_id"])
        if prediction is None:
            raise ValueError(f"Point {point['id']} does not cite a rule prediction")
        outcome = stored_outcome(prediction)
        evidence = point["evidence_json"]
        by_clip.setdefault(point["clip_id"], []).append(
            PersistedPoint(
                point_key=point["point_key"],
                match_point_key=point["match_point_key"],
                start_frame=point["start_frame"],
                end_frame=point["end_frame"],
                segment=evidence["segment"],
                outcome=outcome,
                attempts=_attempts(
                    outcome, attempts.pop(point["id"], ()), frames
                ),
                server_team=point["server_team"],
                winner_team=point["winner_team"],
                server_team_missing_reason=evidence["server_team_missing_reason"],
                winner_team_missing_reason=evidence["winner_team_missing_reason"],
                estimator_version=prediction["estimator_version"],
                input_sha256=prediction["input_sha256"],
                provenance=prediction["provenance_json"],
            )
        )
    if attempts:
        raise ValueError("Serve attempts cite points outside the rule stream")
    clips = {}
    for clip in records["clips"]:
        record = clip["metadata_json"]["point_inference"]
        points = tuple(by_clip.pop(clip["id"], ()))
        if record["boundaries"] != boundaries or record["points"] != len(points):
            raise ValueError(f"{clip['clip_id']}: stored points disagree with the run")
        clips[clip["clip_id"]] = PersistedClip(
            clip["clip_id"],
            clip["split"],
            clip["fps"],
            clip["num_frames"],
            record["missing_reason"],
            points,
        )
    if by_clip or len(clips) != len(records["clips"]):
        raise ValueError("Stored points must belong to unique run clips")
    return PersistedRun(
        run["id"], run["match_manifest_sha256"], boundaries, inference, clips
    )


def match_serves(
    reference: Sequence[int | None], predicted: Sequence[int], window: int
) -> dict[int, int]:
    """Pair reference and predicted serve frames one to one, nearest first."""
    candidates = sorted(
        (abs(frame - truth), index, other)
        for index, truth in enumerate(reference)
        if truth is not None
        for other, frame in enumerate(predicted)
        if abs(frame - truth) <= window
    )
    pairs: dict[int, int] = {}
    for _, index, other in candidates:
        if index not in pairs and other not in pairs.values():
            pairs[index] = other
    return pairs


def observed_point_index(
    bounds: Iterable[tuple[int, int]],
    opening_frame: int | None,
    terminal_frame: int | None,
) -> int | None:
    """Find the first observed segment containing the reference point's anchor."""
    anchor = opening_frame if opening_frame is not None else terminal_frame
    if anchor is None:
        return None
    return next(
        (index for index, (start, end) in enumerate(bounds) if start <= anchor <= end),
        None,
    )


@dataclass(frozen=True, slots=True)
class _Attempt:
    reference: GroundTruthAttempt
    evidence: ServeEvidence
    frame: int | None
    predicted: PersistedAttempt | None


def _team(
    predicted: str | None,
    reference: str | None,
    side: int | None,
    reference_side: int | None,
    missing_reason: str | None,
) -> str:
    """Name the first stage at which a scoring team went wrong."""
    if reference is None:
        return "reference_missing"
    if predicted == reference:
        return "correct"
    if side is None:
        return "side_undecided"
    if reference_side is not None and side != reference_side:
        return "side_wrong"
    if predicted is None:
        return f"team_unresolved:{missing_reason}"
    return "pair_mapping_wrong" if reference_side is not None else "team_wrong"


def _clip_row(
    scored: ScoredClip,
    stored: PersistedClip,
    truth: GroundTruth,
    boundaries: BoundaryKind,
    observations: ServeObservations | None,
) -> dict[str, Any]:
    clip = scored.annotated_clip
    gt = truth.points[clip.clip_id]
    events = {event.source_event_id: event for event in clip.events}
    serves = [
        events.get(attempt.source_event_id) if attempt.source_event_id is not None else None
        for attempt in gt.serve_attempts
    ]
    serve_frames = [event.frame if event is not None else None for event in serves]
    opening = serve_frames[0] if serve_frames else None
    if boundaries == "oracle_clip":
        if len(stored.points) != 1:
            raise ValueError(f"{clip.clip_id}: an oracle clip holds exactly one point")
        primary: PersistedPoint | None = stored.points[0]
    else:
        index = observed_point_index(
            ((point.start_frame, point.end_frame) for point in stored.points),
            opening,
            gt.terminal_frame,
        )
        primary = stored.points[index] if index is not None else None
    predicted = [attempt for point in stored.points for attempt in point.attempts]
    window = int(SERVE_MATCH_WINDOW_S * stored.fps)
    pairs = match_serves(serve_frames, [item.frame for item in predicted], window)
    evidence = classify_serve_attempts(
        gt, scored_clip_timeline(scored),
        observations.get(clip.clip_id, {}) if observations is not None else None,
    )
    attempts = [
        _Attempt(
            reference,
            ref_evidence,
            frame,
            predicted[pairs[index]] if index in pairs else None,
        )
        for index, (reference, ref_evidence, frame) in enumerate(
            zip(gt.serve_attempts, evidence, serve_frames, strict=True)
        )
    ]
    score = scored.confirmed
    server_side = serves[0].court_side if serves and serves[0] is not None else None
    outcome = primary.outcome if primary is not None else PointOutcome()
    first = (
        primary.attempts[0].frame if primary is not None and primary.attempts else None
    )
    return {
        "clip_id": clip.clip_id,
        "split": clip.split,
        "point_count": len(stored.points),
        "merged_points": sum(
            point.segment["merged_segments"] > 1 for point in stored.points
        ),
        "primary_point_key": primary.point_key if primary is not None else None,
        "primary_bounds": [primary.start_frame, primary.end_frame]
        if primary is not None
        else None,
        "reference_opening_frame": opening,
        "predicted_opening_frame": first,
        "reference_terminal_frame": gt.terminal_frame,
        "terminal_inside_point": primary.contains(gt.terminal_frame)
        if primary is not None and gt.terminal_frame is not None
        else None,
        "attempts": attempts,
        "predicted_attempt_count": len(predicted),
        "server_side": (outcome.server_side, server_side),
        "server_team": _team(
            primary.server_team if primary is not None else None,
            score.server if score is not None else None,
            outcome.server_side,
            server_side,
            primary.server_team_missing_reason if primary is not None else None,
        ),
        "winner_team": _team(
            primary.winner_team if primary is not None else None,
            score.winner if score is not None else None,
            outcome.winner_side,
            gt.winner_side,
            primary.winner_team_missing_reason if primary is not None else None,
        ),
        "terminal_cause": (outcome.terminal_cause, gt.terminal_cause),
        "outcome": outcome,
    }


def _attempt_stats(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    attempts: list[_Attempt] = [item for row in rows for item in row["attempts"]]
    matched = [item for item in attempts if item.predicted is not None]
    predicted_count = sum(row["predicted_attempt_count"] for row in rows)

    def pick(value: Callable[[ServeAttempt], Any], item: _Attempt) -> Any:
        return value(item.predicted.attempt) if item.predicted is not None else None

    def known(result: str | None) -> str | None:
        return None if result in (None, "unknown") else result

    results = [
        (
            known(pick(lambda attempt: attempt.result, item)),
            known(item.reference.result),
        )
        for item in attempts
    ]
    labeled = [(pred, ref) for pred, ref in results if ref is not None]
    by_basis = defaultdict(list)
    for item, result in zip(attempts, results, strict=True):
        by_basis[item.evidence.basis.value].append(result)
    faults = [
        (
            pick(lambda attempt: attempt.fault_cause, item),
            item.reference.fault_cause,
        )
        for item in attempts
        if item.reference.result == "fault"
    ]
    return {
        "reference_count": len(attempts),
        "reference_missing_frame_count": sum(item.frame is None for item in attempts),
        "predicted_count": predicted_count,
        "matched": len(matched),
        "recall": _ratio(len(matched), len(attempts)),
        "precision": _ratio(len(matched), predicted_count),
        "absolute_error_frames": _absolute_quantiles(
            [
                float(item.predicted.frame - item.frame)
                for item in matched
                if item.predicted is not None and item.frame is not None
            ]
        ),
        "serve_number": _accuracy(
            [
                (
                    pick(lambda attempt: attempt.serve_number, item),
                    item.reference.serve_number,
                )
                for item in attempts
            ]
        ),
        "result": _accuracy(results),
        "result_by_reference_basis": {
            basis: _accuracy(group) for basis, group in sorted(by_basis.items())
        },
        "result_by_label": {label: _confusion(labeled, label) for label in _LABELS},
        "fault_cause": _accuracy(faults),
    }


def _boundary_stats(
    rows: Sequence[dict[str, Any]], kind: BoundaryKind
) -> dict[str, Any]:
    openings = [
        (row["predicted_opening_frame"], row["reference_opening_frame"])
        for row in rows
        if row["reference_opening_frame"] is not None
    ]
    errors = [float(pred - ref) for pred, ref in openings if pred is not None]
    inside = [
        row["terminal_inside_point"]
        for row in rows
        if row["reference_terminal_frame"] is not None
    ]
    return {
        "kind": kind,
        "clip_count": len(rows),
        "points_per_clip": dict(
            sorted(Counter(row["point_count"] for row in rows).items())
        ),
        "merged_points": sum(row["merged_points"] for row in rows),
        "clips_without_primary_point": sum(
            row["primary_point_key"] is None for row in rows
        ),
        "opening_serve": {
            "reference_count": len(openings),
            "detected": len(errors),
            "absolute_error_frames": _absolute_quantiles(errors),
            "signed_mean_frames": _ratio(sum(errors), len(errors)),
        },
        "reference_terminal_inside_point": {
            "reference_count": len(inside),
            "inside": sum(value is True for value in inside),
        },
    }


def _components(rows: Sequence[dict[str, Any]], kind: BoundaryKind) -> dict[str, Any]:
    return {
        "point_count": len(rows),
        "boundaries": _boundary_stats(rows, kind),
        "serve_attempts": _attempt_stats(rows),
        "server_side": _accuracy([row["server_side"] for row in rows]),
        "teams": {
            fact: dict(sorted(Counter(row[fact] for row in rows).items()))
            for fact in ("server_team", "winner_team")
        },
    }


def _row_record(row: dict[str, Any]) -> dict[str, Any]:
    return {
        **{key: value for key, value in row.items() if key != "outcome"},
        "attempts": [
            {
                "reference_frame": item.frame,
                "reference_evidence": asdict(item.evidence),
                "reference": [
                    item.reference.serve_number,
                    item.reference.replay_index,
                    item.reference.result,
                    item.reference.fault_cause,
                ],
                "predicted_frame": item.predicted.frame
                if item.predicted is not None
                else None,
                "predicted": [
                    item.predicted.attempt.serve_number,
                    item.predicted.attempt.replay_index,
                    item.predicted.attempt.result,
                    item.predicted.attempt.fault_cause,
                ]
                if item.predicted is not None
                else None,
            }
            for item in row["attempts"]
        ],
    }


def evaluate_persisted(
    run: PersistedRun, video: ScoredVideo, gt: GroundTruth,
    *, serve_observations: ServeObservations | None = None,
) -> dict[str, Any]:
    """Score one stored Auto stream on every split of the frozen reference."""
    scored = {clip.annotated_clip.clip_id: clip for clip in video.clips}
    if run.clips.keys() != scored.keys():
        raise ValueError("The Auto ingest and the reference cover different clips")
    if serve_observations is not None and not serve_observations.keys() <= scored.keys():
        raise ValueError("Serve observations refer to a clip outside the reference")
    for clip_id, stored in run.clips.items():
        clip = scored[clip_id].annotated_clip
        if (stored.split, stored.fps, stored.num_frames) != (
            clip.split,
            clip.clip.fps,
            clip.clip.num_frames,
        ):
            raise ValueError(f"{clip_id}: stored timebase or split differs from the match input")
    eligibility = point_eligibility(video)
    rows = [
        _clip_row(clip, run.clips[clip.annotated_clip.clip_id], gt, run.boundaries, serve_observations)
        for clip in video.clips
        if eligibility[clip.annotated_clip.clip_id][1]
    ]
    groups = {
        "overall": rows,
        **{split: [row for row in rows if row["split"] == split] for split in SPLITS},
    }
    report: dict[str, Any] = {
        "boundaries": run.boundaries,
        "serve_match_window_s": SERVE_MATCH_WINDOW_S,
        "components": {
            name: _components(group, run.boundaries) for name, group in groups.items()
        },
    }
    if run.boundaries == "oracle_clip":
        predictions = {}
        for clip_id, stored in run.clips.items():
            [point] = stored.points
            if point.point_key != POINT_KEY:
                raise ValueError(f"{clip_id}: an oracle clip point uses {POINT_KEY!r}")
            predictions[clip_id] = Prediction(
                clip_id,
                point.point_key,
                point.match_point_key,
                point.estimator_version,
                "auto_events",
                point.input_sha256,
                point.provenance,
                point.outcome,
            )
        outcome = evaluate(video, {"auto_events": predictions}, SPLITS, gt)
        outcome.pop("estimated_scores")
        report.update(
            point_outcome={
                name: metrics["point_outcome"]["auto_events"]
                for name, metrics in outcome["metrics"].items()
            },
            point_outcome_high_confidence={
                name: metrics["point_outcome_high_confidence"]["auto_events"]
                for name, metrics in outcome["metrics"].items()
            },
            score_chain={
                name: metrics["score_chain"]
                for name, metrics in outcome["metrics"].items()
            },
            chain_match_complete=outcome["chain_match_complete"],
        )
        errors = {
            row["clip_id"]: row["error_types"]["auto_events"] for row in outcome["rows"]
        }
        for row in rows:
            row["outcome_errors"] = errors[row["clip_id"]]
    else:
        def outcomes(group: Sequence[dict[str, Any]], *, high: bool = False) -> dict[str, Any]:
            points = []
            for row in group:
                reference = gt.points[row["clip_id"]]
                if not high or reference.confidence == "high":
                    points.append((asdict(row["outcome"]), {
                        "winner_side": reference.winner_side,
                        "terminal_gt": asdict(reference),
                    }))
            summary: dict[str, Any] = outcome_statistics(points)
            return summary

        report.update(
            point_outcome={name: outcomes(group) for name, group in groups.items()},
            point_outcome_high_confidence={
                name: outcomes(group, high=True) for name, group in groups.items()
            },
        )
    report["rows"] = [_row_record(row) for row in rows]
    return report
