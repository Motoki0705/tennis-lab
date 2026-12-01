"""Replay v5 train/val through C7's evaluator with controlled ball degradation."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from platform import python_version
from time import perf_counter
from typing import Any

import conditions as design
import evaluate as c7_replay
import numpy as np
import replay_inputs
from numpy.typing import NDArray
from replay_inputs import (
    REFERENCE_PINS,
    ReferenceClip,
    ball_samples,
    checked_json,
    load_reference_clips,
    load_track,
    require_pin,
)
from src.tennis_scene.evaluation.ball3d.degradation import (
    FrameSpan,
    event_windows,
    span_mask,
)

from src.tennis_scene.analytics.geometry import MatchFormat
from src.tennis_scene.analytics.ingest.auto import read_settings
from src.tennis_scene.analytics.point_outcome.auto_point import POINT_INFERENCE_VERSION
from src.tennis_scene.analytics.point_outcome.inputs import _read_assembly
from src.tennis_scene.analytics.point_outcome.rule_evidence import resolve_rule_teams
from src.tennis_scene.analytics.profiles import CourtNetProfile, resolve_profile
from src.tennis_scene.evaluation.ball3d.coverage import (
    BallCoverage,
    BallSamples,
    SpanCoverage,
    compare_ball,
    sample_ball,
    span_coverage,
    summarize_ball_coverage,
    summarize_span_coverage,
)
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic

RUN = Path(__file__).resolve().parent
REGISTRATION_HEAD = "e95c9d11b55178887d127346faf9b24e0bbef3aa"
C7 = RUN.parent / "run-i2992-auto-ball-coverage"
C9 = RUN.parent / "run-i3021-ball3d-stage-diagnosis"
C10 = RUN.parent / "run-i3029-ball-acceptance-multiview"
SERVE_SPANS = {"landing": "serve_to_landing", "reply": "serve_to_reply"}
C9_WINDOWS = ("union", *SERVE_SPANS.values(), *design.EVENTS)
SPLITS = ("train", "val", "train_val")


def git(cwd: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(cwd), *args], text=True).strip()


def read_plan() -> dict[str, Any]:
    path = RUN / "conditions.json"
    registered = git(RUN, "show", f"{REGISTRATION_HEAD}:./{path.name}")
    if path.read_text(encoding="utf-8").strip() != registered:
        raise ValueError("The experimental conditions differ from preregistration")
    plan: dict[str, Any] = json.loads(registered)
    if (
        plan["schema"] != "auto_ball_degradation.v1"
        or plan["point_rule"] != POINT_INFERENCE_VERSION
    ):
        raise ValueError(
            "The preregistered scenario and point rule must match the evaluator"
        )
    return plan


def reference_anchors(
    v5: Path, row: dict[str, Any], clip: ReferenceClip
) -> dict[str, tuple[int, ...]]:
    directory, index, _ = _read_assembly(v5, row)
    event_ref = row["ball_events"]["component"]
    if index["artifacts"]["event_detection"] != event_ref:
        raise ValueError(
            f"{clip.observations.clip_id}: inconsistent event evidence lineage"
        )
    evidence = read_component_descriptor(
        directory,
        event_ref,
        node="event_detection",
        source_sha256=index["source_sha256"],
    )["payload"]["event_evidence"]["events"]
    frames = {item["source_event_id"]: item["frame"] for item in evidence}
    if len(frames) != len(evidence):
        raise ValueError(f"{clip.observations.clip_id}: duplicate source event ID")
    result = {
        "serve": tuple(frame for frame in clip.serve_frames if frame is not None),
        "landing": tuple(
            span.landing for span in clip.serve_spans if span.landing is not None
        ),
        "reply": tuple(
            span.reply for span in clip.serve_spans if span.reply is not None
        ),
    }
    for name, event in (
        ("deciding_contact", clip.truth.deciding_contact_event_id),
        ("terminal_event", clip.truth.terminal_event_id),
    ):
        result[name] = () if event is None else (frames[event],)
    return result


def reference_windows(
    clip: ReferenceClip, anchors: Mapping[str, tuple[int, ...]]
) -> dict[str, tuple[FrameSpan, ...]]:
    return {
        "serve_to_landing": tuple(
            (span.start, span.landing + 1)
            for span in clip.serve_spans
            if span.landing is not None
        ),
        "serve_to_reply": tuple(
            (span.start, span.reply + 1)
            for span in clip.serve_spans
            if span.reply is not None
        ),
        **{
            name: event_windows(clip.observations.frames, frames, 3)
            for name, frames in anchors.items()
        },
    }


@dataclass(frozen=True)
class PreparedClip:
    reference: ReferenceClip
    balls: design.ClipBalls
    spans: Mapping[str, tuple[FrameSpan, ...]]
    windows: Mapping[str, NDArray[np.bool_]]


def prepare_clips(
    references: Sequence[ReferenceClip],
    v5: Path,
    track_paths: Mapping[str, Path],
    track_pins: Mapping[str, str],
    c9_root: Path,
    c9: Mapping[str, Any],
) -> list[PreparedClip]:
    tracks = {
        name: load_track(path, track_pins[name]) for name, path in track_paths.items()
    }
    axis = [segment.interval for segment in tracks["baseline"]]
    if (
        any(
            [segment.interval for segment in track] != axis for track in tracks.values()
        )
        or axis[0].start_sec > min(clip.start for clip in references)
        or axis[-1].end_sec < max(clip.end for clip in references)
    ):
        raise ValueError(
            "Detector tracks must share the C7 clock and span the train/val clips"
        )
    entries = c9["clip_evidence"]
    if tuple(c9["window_order"]) != C9_WINDOWS or set(entries) != {
        clip.observations.clip_id for clip in references
    }:
        raise ValueError("The C9 windows must cover the same fixed train/val inventory")
    manifest = checked_json(v5 / "manifest.json", REFERENCE_PINS["v5_manifest"])
    rows = {row["clip_id"]: row for row in manifest["clips"]}
    result = []
    for index, clip in enumerate(references):
        key = clip.observations.clip_id
        times = clip.times
        sampled = {
            name: sample_ball(segments, times) for name, segments in tracks.items()
        }
        anchors = reference_anchors(v5, rows[key], clip)
        spans = reference_windows(clip, anchors)
        masks = np.stack(
            [span_mask(len(times), spans[name]) for name in C9_WINDOWS[1:]]
        )
        union = masks.any(axis=0)
        windows = np.concatenate((union[None, :], masks))
        path = c9_root / "frames" / f"{key.rsplit('/', 1)[1]}.npz"
        require_pin(path, entries[key]["sha256"])
        with np.load(path, allow_pickle=False) as evidence:
            if (
                entries[key]["split"] != clip.split
                or not np.array_equal(evidence["frame"], np.flatnonzero(union))
                or not np.array_equal(evidence["time_sec"], times[union])
                or not np.array_equal(evidence["windows"], windows[:, union])
                or not np.array_equal(
                    evidence["observed_3d"], sampled["baseline"].observed[union]
                )
            ):
                raise ValueError(
                    f"{key}: reconstructed windows or baseline differ from C9"
                )
        result.append(
            PreparedClip(
                clip,
                design.ClipBalls(
                    index, ball_samples(clip.observations), sampled, anchors
                ),
                spans,
                dict(zip(C9_WINDOWS, windows, strict=True)),
            )
        )
    return result


def hold_reasons(
    clip: ReferenceClip, points: Sequence[c7_replay.PredictedPoint]
) -> dict[str, dict[str, int]]:
    pairs, _ = c7_replay.match_point(clip.point_bounds, points)
    point_holds = Counter(
        point.outcome.hold_reason for point in points if point.outcome.hold_reason
    )
    terminal: dict[str, int] = {}
    winner: dict[str, int] = {}
    if not pairs:
        terminal = winner = {"no_point_match" if points else "no_predicted_point": 1}
    else:
        point = points[pairs[0]]
        outcome = point.outcome
        if outcome.terminal_cause == "unknown":
            terminal[
                outcome.cause_hold_reason
                or outcome.hold_reason
                or "reason_not_recorded"
            ] = 1
        if point.winner_team is None:
            reason = outcome.hold_reason
            if not reason:
                _, evidence = resolve_rule_teams(
                    clip.pairs,
                    outcome.server_side,
                    point.attempts[0][0] if point.attempts else None,
                    outcome.winner_side,
                    outcome.terminal_frame,
                )
                reason = evidence["winner_team_missing_reason"]
            winner[reason or "reason_not_recorded"] = 1
    return {
        "terminal_cause": terminal,
        "winner_team": winner,
        "all_predicted_points": dict(point_holds),
    }


def subset(ball: BallSamples, mask: NDArray[np.bool_]) -> BallSamples:
    return BallSamples(ball.positions[mask], ball.observed[mask], ball.available[mask])


@dataclass(frozen=True)
class Measurement:
    rules: c7_replay.RuleScore
    holds: Mapping[str, Mapping[str, int]]
    coverage: Mapping[str, BallCoverage]
    continuity: Mapping[str, tuple[SpanCoverage, ...]]
    placed_gaps: int


def measure_clip(
    clip: PreparedClip,
    specs: Sequence[design.Condition],
    profile: CourtNetProfile,
    match_format: MatchFormat,
    *,
    max_gap: int,
    outlier_m: float,
) -> dict[str, Measurement]:
    reference = clip.balls.annotation
    scoped_reference = {
        scope: subset(reference, window) for scope, window in clip.windows.items()
    }
    result = {}
    for spec in specs:
        ball, placed_gaps = design.apply_condition(
            clip.balls, spec, max_gap=max_gap, outlier_m=outlier_m
        )
        points = c7_replay.replay(clip.reference, ball, profile, match_format)
        coverage = {"clip": compare_ball(ball, reference)}
        coverage.update(
            {
                scope: compare_ball(subset(ball, window), scoped_reference[scope])
                for scope, window in clip.windows.items()
            }
        )
        continuity = {
            scope: tuple(
                span_coverage(ball.observed, start, end) for start, end in spans
            )
            for scope, spans in clip.spans.items()
        }
        result[spec.name] = Measurement(
            c7_replay.score_rule(clip.reference, points),
            hold_reasons(clip.reference, points),
            coverage,
            continuity,
            placed_gaps,
        )
    return result


def summarize(rows: Sequence[Measurement]) -> dict[str, Any]:
    holds: dict[str, Counter[str]] = {kind: Counter() for kind in rows[0].holds}
    for row in rows:
        for kind, counts in row.holds.items():
            holds[kind].update(counts)
    continuity: dict[str, Any] = {}
    for scope in rows[0].continuity:
        spans = [span for row in rows for span in row.continuity[scope]]
        continuity[scope] = {
            **summarize_span_coverage(spans),
            "longest_gap_p90_frames": float(
                np.quantile([span.longest_gap for span in spans], 0.9)
            )
            if spans
            else None,
        }
    return {
        "clips": len(rows),
        "rules": c7_replay.summarize_rules([row.rules for row in rows]),
        "holds": {kind: dict(counts) for kind, counts in holds.items()},
        "coverage": {
            scope: summarize_ball_coverage([row.coverage[scope] for row in rows])
            for scope in rows[0].coverage
        },
        "continuity": continuity,
        "placed_gaps": sum(row.placed_gaps for row in rows),
    }


def rate(decisions: Mapping[str, int]) -> Fraction | None:
    wrong = decisions["false_confirmed"]
    total = decisions["correct"] + wrong
    return Fraction(wrong, total) if total else None


def retains_decisions(
    rules: Mapping[str, Any], reference: Mapping[str, Any], plan: Mapping[str, Any]
) -> bool:
    base_rate = rate(reference["terminal_and_winner"])
    measured_rate = rate(rules["terminal_and_winner"])
    if base_rate is None or measured_rate is None:
        return False
    threshold = Fraction(str(plan["correct_retention"]))
    return all(
        rules[key]["correct"] >= threshold * reference[key]["correct"]
        for key in ("terminal_cause", "winner_team")
    ) and measured_rate <= base_rate + Fraction(
        str(plan["max_false_confirmation_increase"])
    )


def check_controls(
    measured: Mapping[str, Any], c7: Mapping[str, Any], c10: Mapping[str, Any]
) -> None:
    for condition in ("annotation_ball", "baseline", "score-020", "pair-020-temporal"):
        for split in SPLITS:
            summary = measured[condition][split]
            actual = {
                "clips": summary["clips"],
                "ball_3d": summary["coverage"]["clip"],
                "rules": summary["rules"],
                "serve_continuity": {
                    kind: {
                        k: v
                        for k, v in summary["continuity"][scope].items()
                        if k != "longest_gap_p90_frames"
                    }
                    for kind, scope in SERVE_SPANS.items()
                },
            }
            prior = c10 if condition == "pair-020-temporal" else c7
            if actual != prior["conditions"][condition][split]:
                raise ValueError(
                    f"The {condition}/{split} control differs from its pinned summary"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "v5",
        "timeline",
        "s3-export",
        "terminal-gt",
        "serve-observations",
        "settings",
        "baseline-track",
        "score-020-track",
        "pair-020-temporal-track",
        "c9-evidence",
        "output",
    ):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--controls-only", action="store_true", help="Replay the four pinned controls"
    )
    args = parser.parse_args()
    began = perf_counter()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if git(Path.cwd(), "status", "--porcelain", "--", "src") or git(
        RUN, "status", "--porcelain", "--", "."
    ):
        raise ValueError("Commit the implementation and run scripts before measuring")
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(Path("outputs").resolve()):
        raise ValueError("Use a new versioned directory under outputs/")

    plan = read_plan()
    c7 = checked_json(C7 / "train-val-summary.json", plan["c7_summary_sha256"])
    c9 = checked_json(C9 / "train-val-stage-summary.json", plan["c9_summary_sha256"])
    c10 = checked_json(C10 / "train-val-summary.json", plan["c10_summary_sha256"])
    require_pin(Path(c7_replay.__file__), plan["c7_evaluate_sha256"])
    require_pin(Path(replay_inputs.__file__), c7["inputs_sha256"]["replay_inputs"])
    settings = read_settings(args.settings)
    if settings.sha256 != REFERENCE_PINS["match_settings"]:
        raise ValueError("Use the pinned C3 match settings")
    profile = resolve_profile(
        dataset_id=replay_inputs.DATASET_ID,
        sport_type=settings.match.to_dict()["rules"]["type"],
    )
    track_paths = {
        "baseline": args.baseline_track,
        "score-020": args.score_020_track,
        "pair-020-temporal": args.pair_020_temporal_track,
    }
    track_pins = {
        "baseline": c7["candidates"]["baseline"]["track_sha256"],
        "score-020": c7["candidates"]["score-020"]["track_sha256"],
        "pair-020-temporal": c10["track_sha256"]["pair-020-temporal"],
    }
    references = load_reference_clips(
        args.v5,
        args.timeline,
        args.s3_export,
        args.terminal_gt,
        args.serve_observations,
        pilot=False,
    )
    if Counter(clip.split for clip in references) != plan["clips"]:
        raise ValueError("Unexpected train/val split")
    clips = prepare_clips(
        references, args.v5, track_paths, track_pins, args.c9_evidence, c9
    )
    specs = design.conditions(plan)
    if len(specs) != 116 or len({spec.name for spec in specs}) != len(specs):
        raise ValueError("The registered grid must expand to 116 distinct conditions")
    if args.controls_only:
        specs = tuple(
            spec for spec in specs if spec.family in ("annotation", "detector")
        )
    output.mkdir(parents=True, exist_ok=False)
    print(
        f"Verified C7/C9/C10 evidence and loaded {len(clips)} clips in {perf_counter() - began:.2f} s",
        flush=True,
    )

    measure = partial(
        measure_clip,
        specs=specs,
        profile=profile,
        match_format=settings.match_format,
        max_gap=max(plan["gap_length_frames"]),
        outlier_m=plan["outlier_displacement_m"],
    )
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=get_context("spawn")
    ) as pool:
        results = list(pool.map(measure, clips))
    print(f"Replayed {len(clips) * len(specs)} clip/condition pairs", flush=True)
    groups = {
        split: [
            i
            for i, clip in enumerate(references)
            if split == "train_val" or clip.split == split
        ]
        for split in SPLITS
    }
    summary = {
        spec.name: {
            split: summarize([results[i][spec.name] for i in idx])
            for split, idx in groups.items()
        }
        for spec in specs
    }
    check_controls(summary, c7, c10)
    for condition in summary.values():
        for split in SPLITS:
            condition[split]["retains_decisions"] = retains_decisions(
                condition[split]["rules"],
                summary["annotation_ball"][split]["rules"],
                plan,
            )
    per_clip = {
        clip.observations.clip_id: {
            "split": clip.split,
            "conditions": {
                name: {
                    "rules": asdict(row.rules),
                    "holds": row.holds,
                    "placed_gaps": row.placed_gaps,
                }
                for name, row in rows.items()
            },
        }
        for clip, rows in zip(references, results, strict=True)
    }
    write_json_atomic(output / "per-clip.json", per_clip)
    write_json_atomic(
        output / "report.json",
        {
            "schema": plan["schema"],
            "point_rule": plan["point_rule"],
            "registration_head": REGISTRATION_HEAD,
            "implementation_head": git(Path.cwd(), "rev-parse", "HEAD"),
            "record_head": git(RUN, "rev-parse", "HEAD"),
            "versions": {"python": python_version(), "numpy": np.__version__},
            "input_sha256": {
                **REFERENCE_PINS,
                **{
                    key: value for key, value in plan.items() if key.endswith("_sha256")
                },
                "evaluation_conditions": dual_sha256(RUN / "conditions.json"),
                "c7_replay_inputs": c7["inputs_sha256"]["replay_inputs"],
                "tracks": track_pins,
            },
            "per_clip_sha256": dual_sha256(output / "per-clip.json"),
            "clip_counts": plan["clips"],
            "c9_windows": C9_WINDOWS,
            "design": [asdict(spec) for spec in specs],
            "conditions": summary,
            "gpu_seconds": 0,
            "cpu_wall_seconds_through_report": perf_counter() - began,
        },
    )
    print(
        f"Verified controls for all splits, elapsed {perf_counter() - began:.2f} s",
        flush=True,
    )


if __name__ == "__main__":
    main()
