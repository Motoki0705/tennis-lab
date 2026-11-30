"""Replace only v5's ball and evaluate the frozen C3 point rules on train/val."""

from __future__ import annotations

import argparse
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from time import perf_counter
from typing import Any

from replay_inputs import (
    C6_PIN,
    DATASET_ID,
    REFERENCE_PINS,
    SETTINGS_PIN,
    VIDEO_ID,
    ReferenceClip,
    ball_samples,
    load_pilot,
    load_reference_clips,
    load_track,
)
from src.tennis_scene.evaluation.ball3d.coverage import (
    BallCoverage,
    BallSamples,
    SpanCoverage,
    TimedBall,
    compare_ball,
    sample_ball,
    span_coverage,
    summarize_ball_coverage,
    summarize_span_coverage,
)

from src.tennis_scene.analytics.db.auto_points import point_frames
from src.tennis_scene.analytics.events import stream_coverage
from src.tennis_scene.analytics.geometry import MatchFormat
from src.tennis_scene.analytics.ingest.auto import read_settings
from src.tennis_scene.analytics.point_outcome.auto_point import (
    POINT_INFERENCE_VERSION,
    infer_points,
    rule_stream,
)
from src.tennis_scene.analytics.point_outcome.rule_evidence import resolve_rule_teams
from src.tennis_scene.analytics.point_outcome.rules import PointOutcome, ServeAttempt
from src.tennis_scene.analytics.point_outcome.stored import (
    SERVE_MATCH_WINDOW_S,
    match_serves,
)
from src.tennis_scene.analytics.profiles import CourtNetProfile, resolve_profile
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic

POINT_IOU_MIN = 0.10
Fact = str | int | None


@dataclass(frozen=True, slots=True)
class RuleDecisions:
    references: int
    decided: int
    correct: int
    false_confirmed: int
    unverifiable: int

    def record(self) -> dict[str, int | float | None]:
        scored = self.correct + self.false_confirmed
        return {
            **asdict(self),
            "false_confirmed_rate": self.false_confirmed / scored if scored else None,
        }


def score_decisions(
    reference: Sequence[Fact],
    predicted: Sequence[Fact],
    pairs: Mapping[int, int],
) -> RuleDecisions:
    compared = [
        (reference[i], predicted[j])
        for i, j in pairs.items()
        if predicted[j] is not None
    ]
    correct = sum(ref is not None and ref == pred for ref, pred in compared)
    unverifiable = sum(ref is None for ref, _ in compared)
    decided = sum(pred is not None for pred in predicted)
    return RuleDecisions(
        sum(ref is not None for ref in reference),
        decided,
        correct,
        decided - correct - unverifiable,
        unverifiable,
    )


@dataclass(frozen=True, slots=True)
class PredictedPoint:
    bounds: tuple[float, float]
    outcome: PointOutcome
    winner_team: str | None
    attempts: tuple[tuple[int, ServeAttempt], ...]


def replay(
    clip: ReferenceClip,
    ball: BallSamples,
    profile: CourtNetProfile,
    match_format: MatchFormat,
) -> list[PredictedPoint]:
    observed = replace(
        clip.observations,
        arrays={
            **clip.observations.arrays,
            "ball_3d": ball.positions,
            "ball_3d_valid": ball.available,
        },
    )
    stream = rule_stream(observed)
    points = infer_points(
        observed.hitter_scene(),
        observed.trajectory(stream_coverage(stream)),
        stream,
        profile=profile,
        match_format=match_format,
        boundaries="observed",
    )
    frames = {row.contact.source_event_id: row.contact.frame for row in stream.events}
    result = []
    for point in points:
        outcome = point.outcome
        attempts = tuple((frames[a.source_event_id], a) for a in outcome.serve_attempts)
        teams, _ = resolve_rule_teams(
            clip.pairs,
            outcome.server_side,
            attempts[0][0] if attempts else None,
            outcome.winner_side,
            outcome.terminal_frame,
        )
        start, end = point_frames(point)
        result.append(
            PredictedPoint(
                (
                    clip.start + start / observed.fps,
                    clip.start + (end + 1) / observed.fps,
                ),
                outcome,
                teams["winner_team"],
                attempts,
            )
        )
    return result


def match_point(
    bounds: tuple[float, float],
    predictions: Sequence[PredictedPoint],
) -> tuple[dict[int, int], float | None]:
    left, right = bounds
    overlaps = [
        max(0.0, min(right, end) - max(left, start))
        / (max(right, end) - min(left, start))
        for start, end in (point.bounds for point in predictions)
    ]
    best = max(range(len(overlaps)), key=overlaps.__getitem__, default=None)
    if best is None or overlaps[best] < POINT_IOU_MIN:
        return {}, None
    return {0: best}, overlaps[best]


@dataclass(frozen=True, slots=True)
class RuleScore:
    predicted_points: int
    point_iou: float | None
    reference_attempts: int
    timed_reference_attempts: int
    predicted_attempts: int
    matched_attempts: int
    number: RuleDecisions
    result: RuleDecisions
    terminal_cause: RuleDecisions
    winner_team: RuleDecisions


def score_rule(clip: ReferenceClip, predictions: Sequence[PredictedPoint]) -> RuleScore:
    point_pairs, iou = match_point(clip.point_bounds, predictions)
    attempts = [attempt for point in predictions for attempt in point.attempts]
    # Frame differences are integral on one clip's clock.
    window = int(SERVE_MATCH_WINDOW_S * clip.observations.fps)
    attempt_pairs = match_serves(
        clip.serve_frames, [frame for frame, _ in attempts], window
    )
    gt = clip.truth
    return RuleScore(
        len(predictions),
        iou,
        len(gt.serve_attempts),
        sum(frame is not None for frame in clip.serve_frames),
        len(attempts),
        len(attempt_pairs),
        score_decisions(
            [attempt.serve_number for attempt in gt.serve_attempts],
            [attempt.serve_number for _, attempt in attempts],
            attempt_pairs,
        ),
        score_decisions(
            [known(attempt.result) for attempt in gt.serve_attempts],
            [known(attempt.result) for _, attempt in attempts],
            attempt_pairs,
        ),
        score_decisions(
            [known(gt.terminal_cause) if gt.confidence == "high" else None],
            [known(point.outcome.terminal_cause) for point in predictions],
            point_pairs,
        ),
        score_decisions(
            [gt.winner_team], [point.winner_team for point in predictions], point_pairs
        ),
    )


def known(value: str) -> str | None:
    return None if value == "unknown" else value


def summarize_rules(rows: Sequence[RuleScore]) -> dict[str, Any]:
    def decisions(values: Sequence[RuleDecisions]) -> RuleDecisions:
        return RuleDecisions(
            **{
                field.name: sum(getattr(value, field.name) for value in values)
                for field in fields(RuleDecisions)
            }
        )

    terminal = decisions([row.terminal_cause for row in rows])
    winner = decisions([row.winner_team for row in rows])
    predicted = sum(row.predicted_attempts for row in rows)
    matched = sum(row.matched_attempts for row in rows)
    return {
        "points": {
            "references": len(rows),
            "predicted": sum(row.predicted_points for row in rows),
            "matched": sum(row.point_iou is not None for row in rows),
        },
        "attempts": {
            "references": sum(row.reference_attempts for row in rows),
            "timed_references": sum(row.timed_reference_attempts for row in rows),
            "predicted": predicted,
            "matched": matched,
            "unmatched_predictions": predicted - matched,
            "number": decisions([row.number for row in rows]).record(),
            "result": decisions([row.result for row in rows]).record(),
        },
        "terminal_cause": terminal.record(),
        "winner_team": winner.record(),
        "terminal_and_winner": decisions([terminal, winner]).record(),
    }


@dataclass(frozen=True, slots=True)
class ClipResult:
    clip: ReferenceClip
    ball: BallCoverage
    landing: tuple[SpanCoverage, ...]
    reply: tuple[SpanCoverage, ...]
    rule: RuleScore


def run_condition(
    clips: Sequence[ReferenceClip],
    donors: Sequence[TimedBall] | None,
    profile: CourtNetProfile,
    match_format: MatchFormat,
) -> dict[str, Any]:
    results = []
    for clip in clips:
        reference = ball_samples(clip.observations)
        ball = reference if donors is None else sample_ball(donors, clip.times)
        results.append(
            ClipResult(
                clip,
                compare_ball(ball, reference),
                tuple(
                    span_coverage(ball.observed, span.start, span.landing + 1)
                    for span in clip.serve_spans
                    if span.landing is not None
                ),
                tuple(
                    span_coverage(ball.observed, span.start, span.reply + 1)
                    for span in clip.serve_spans
                    if span.reply is not None
                ),
                score_rule(clip, replay(clip, ball, profile, match_format)),
            )
        )

    def summary(group: Sequence[ClipResult]) -> dict[str, Any]:
        return {
            "clips": len(group),
            "ball_3d": summarize_ball_coverage([row.ball for row in group]),
            "serve_continuity": {
                "landing": summarize_span_coverage(
                    [span for row in group for span in row.landing]
                ),
                "reply": summarize_span_coverage(
                    [span for row in group for span in row.reply]
                ),
            },
            "rules": summarize_rules([row.rule for row in group]),
        }

    return {
        "train_val": summary(results),
        "train": summary([row for row in results if row.clip.split == "train"]),
        "val": summary([row for row in results if row.clip.split == "val"]),
        "per_clip": {
            row.clip.observations.clip_id: {
                "split": row.clip.split,
                "opening_frame": row.clip.opening,
                "serve_frames": row.clip.serve_frames,
                "serve_evidence": [asdict(item) for item in row.clip.serve_evidence],
                "serve_spans": [asdict(span) for span in row.clip.serve_spans],
                "point_iou": row.rule.point_iou,
                **summary([row]),
            }
            for row in results
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v5", "s3-export", "terminal-gt", "serve-observations", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--settings",
        type=Path,
        default=Path(
            "knowledge/runs/run-i2937-auto-point-rule-stream/match-settings.json"
        ),
    )
    parser.add_argument(
        "--timeline",
        type=Path,
        default=Path("knowledge/runs/run-i2937-b2-ball-first-pilot/reference.json"),
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--pilot-release", type=Path, help="Run the 11-clip train/val smoke check"
    )
    group.add_argument(
        "--candidate",
        action="append",
        nargs=3,
        metavar=("NAME", "TRACK", "SHA256"),
        help="Evaluate a pinned full-length chunk track. Repeat for each candidate",
    )
    args = parser.parse_args()

    if POINT_INFERENCE_VERSION != "analytics.point_rule.v3":
        raise ValueError("Use the frozen C3 point rule")
    if subprocess.check_output(["git", "status", "--porcelain", "--", "src"], text=True):
        raise ValueError("Run from a checkout with a committed implementation")
    implementation_head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    output = args.output.resolve()
    if (
        not output.is_relative_to(Path("outputs").resolve())
        or output.suffix != ".json"
        or output.exists()
    ):
        raise ValueError("Use a new versioned JSON output under outputs/")
    settings = read_settings(args.settings)
    if settings.sha256 != SETTINGS_PIN:
        raise ValueError("Use the frozen C3 match settings")
    began = perf_counter()
    clips = load_reference_clips(
        args.v5,
        args.timeline,
        args.s3_export,
        args.terminal_gt,
        args.serve_observations,
        pilot=args.pilot_release is not None,
    )
    profile = resolve_profile(
        dataset_id=DATASET_ID, sport_type=settings.match.to_dict()["rules"]["type"]
    )
    expected_start = min(clip.start for clip in clips)
    expected_end = max(clip.end for clip in clips)
    if args.pilot_release is not None:
        tracks = [("pilot_c6", load_pilot(args.pilot_release, clips), C6_PIN)]
    else:
        tracks = []
        axis = None
        for name, path, digest in args.candidate:
            if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) or name in {
                "annotation_ball",
                *(item[0] for item in tracks),
            }:
                raise ValueError(f"Invalid or repeated condition name: {name}")
            segments = load_track(Path(path), digest)
            now = [(part.start_sec, part.end_sec, part.fps) for part in segments]
            if (axis is not None and axis != now) or (
                segments[0].start_sec > expected_start
                or segments[-1].end_sec < expected_end
            ):
                raise ValueError(
                    "Candidates must share one full source interval covering train/val"
                )
            axis = now
            tracks.append((name, segments, digest))

    results = {
        "annotation_ball": run_condition(clips, None, profile, settings.match_format)
    }
    for name, segments, _ in tracks:
        results[name] = run_condition(clips, segments, profile, settings.match_format)
    script = Path(__file__).resolve()
    write_json_atomic(
        output,
        {
            "schema": "auto_ball_coverage_evaluation.v1",
            "scope": "pilot_train_val"
            if args.pilot_release is not None
            else "train_val",
            "dataset_id": DATASET_ID,
            "video_id": VIDEO_ID,
            "implementation_head": implementation_head,
            "evaluation_sha256": dual_sha256(script),
            "replay_inputs_sha256": dual_sha256(script.with_name("replay_inputs.py")),
            "evaluation_plan_sha256": dual_sha256(
                script.with_name("evaluation-plan.md")
            ),
            "point_rule": POINT_INFERENCE_VERSION,
            "match_format": settings.match_format,
            "court_profile": profile.to_record(),
            "point_iou_min": POINT_IOU_MIN,
            "serve_match_window_s": SERVE_MATCH_WINDOW_S,
            "inputs_sha256": {
                **REFERENCE_PINS,
                "detector_ball": {name: digest for name, _, digest in tracks},
            },
            "conditions": results,
            "wall_seconds": perf_counter() - began,
        },
    )


if __name__ == "__main__":
    main()
