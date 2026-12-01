"""Swap observations in an evaluation-only replay of the frozen point rules."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from runpy import run_path
from time import perf_counter

import numpy as np
from clock_audit import C6_PIN, Clip, checked_json, load_trial, matching_frames
from refine_windows import CHECKPOINT_PIN

from src.tennis_scene.analytics.db.auto_points import point_frames
from src.tennis_scene.analytics.events import (
    EventStream,
    coverage_intervals,
    stream_coverage,
)
from src.tennis_scene.analytics.hitter import estimate_hitter
from src.tennis_scene.analytics.point_outcome.auto_point import (
    POINT_INFERENCE_VERSION,
    AutoPointInference,
    infer_points,
    rule_contacts,
    rule_stream,
    segment_points,
    stored_outcome,
)
from src.tennis_scene.analytics.point_outcome.inputs import (
    ObservationClip,
    serve_candidates,
)
from src.tennis_scene.analytics.point_outcome.rule_evidence import resolve_rule_teams
from src.tennis_scene.analytics.point_outcome.stored import (
    SERVE_MATCH_WINDOW_S,
    match_serves,
)
from src.tennis_scene.analytics.profiles import resolve_profile
from src.utils.checksum import dual_sha256
from src.utils.io import load_json, write_json_atomic

C6_DB_PIN = "116c73b5109e9a4e5eba84afc3eb49dea51ffc77f4ed4749cf5568b1622d0160"
C3_DB_PIN = "9442ffc9646aff282b5e7d4d464472226c616f4f608af2a3ef5bed9ce1768918"
GT_PIN = "6e95776e4fb5aefbc3faa105898d2a65d32497842e59e87beb099c15d8abca02"


@dataclass(frozen=True)
class Episode:
    clip: Clip
    observed: ObservationClip
    stream: EventStream
    points: tuple[AutoPointInference, ...]
    pairs: list[dict]

    def time(self, frame):
        return self.clip.start + frame / self.observed.fps


def pair_rows(export):
    keys = {row["id"]: row["clip_id"] for row in export["clips"]}
    by_clip = defaultdict(list)
    for row in export["team_pair_assignments"]:
        by_clip[keys[row["clip_id"]]].append(row)
    return by_clip


def with_ball(clip, positions, valid):
    arrays = {
        **clip.observed.arrays,
        "ball_3d": positions,
        "ball_3d_valid": valid,
    }
    return replace(clip.observed, arrays=arrays)


def transferred_ball(target, sources):
    frames = target.observed.frames
    positions = np.zeros((frames, 3), dtype=np.float32)
    valid, assigned = np.zeros((2, frames), dtype=bool)
    for source in sources:
        i, j = matching_frames(source, target.times)
        if assigned[i].any():
            raise ValueError(f"Ball donors overlap on {target.key}")
        assigned[i] = True
        arrays = source.observed.arrays
        valid[i] = arrays["ball_3d_valid"][j]
        positions[i] = arrays["ball_3d"][j]
    return positions, valid, assigned


def replay(clips, observations, pairs, profile):
    replayed = []
    for clip, observed in zip(clips, observations, strict=True):
        stream = rule_stream(observed)
        points = infer_points(
            observed.hitter_scene(),
            observed.trajectory(stream_coverage(stream)),
            stream,
            profile=profile,
            match_format="doubles",
            boundaries="observed",
        )
        replayed.append(Episode(clip, observed, stream, points, pairs[clip.key]))
    return replayed


def verify_native(episodes, export):
    stored = defaultdict(list)
    for row in export["points"]:
        stored[row["clip_id"]].append(row)
    clip_ids = {row["clip_id"]: row["id"] for row in export["clips"]}
    predictions = {row["id"]: row for row in export["point_outcome_predictions"]}
    for episode in episodes:
        for point, old in zip(
            episode.points,
            sorted(
                stored[clip_ids[episode.clip.key]], key=lambda row: row["start_frame"]
            ),
            strict=True,
        ):
            if (
                point.point_key,
                *point_frames(point),
                point.outcome,
            ) != (
                old["point_key"],
                old["start_frame"],
                old["end_frame"],
                stored_outcome(predictions[old["outcome_prediction_id"]]),
            ):
                raise ValueError(
                    f"Replay changed the saved native prediction: {episode.clip.key}"
                )


def prediction_rows(episodes):
    rows = []
    for episode in episodes:
        frames = {
            row.contact.source_event_id: row.contact.frame
            for row in episode.stream.events
        }
        for point in episode.points:
            result = point.outcome
            attempts = [
                (episode.time(frames[a.source_event_id]), a)
                for a in result.serve_attempts
            ]
            start, end = point_frames(point)
            first = (
                frames[result.serve_attempts[0].source_event_id]
                if result.serve_attempts
                else None
            )
            teams, binding = resolve_rule_teams(
                episode.pairs,
                result.server_side,
                first,
                result.winner_side,
                result.terminal_frame,
            )
            rows.append(
                {
                    "clip_id": episode.clip.key,
                    "point_key": point.point_key,
                    "interval": (episode.time(start), episode.time(end + 1)),
                    "end": episode.time(end),
                    "point": point,
                    "attempts": attempts,
                    "teams": teams,
                    "binding": binding,
                }
            )
    return rows


def reference_rows(sample, c3_rows, gt, time_at):
    rows = []
    for clip in sample:
        key = clip["clip_id"]
        opening = time_at(clip, clip["reference_opening_frame"])
        terminal = time_at(clip, clip["reference_terminal_frame"])
        rows.append(
            {
                **clip,
                "opening": opening,
                "terminal": terminal,
                "interval": (
                    opening if opening is not None else clip["global_start_sec"],
                    terminal if terminal is not None else clip["global_end_sec"],
                ),
                "truth": gt[key],
                "attempts": c3_rows[key]["attempts"],
                "server_side": c3_rows[key]["server_side"][1],
            }
        )
    return rows


def verify_v5_native(episodes, expected):
    for episode in episodes:
        row = expected[episode.clip.key]
        primary = next(
            (p for p in episode.points if p.point_key == row["primary_point_key"]), None
        )
        if (
            len(episode.points) != row["point_count"]
            or sum(len(p.outcome.serve_attempts) for p in episode.points)
            != row["predicted_attempt_count"]
            or (list(point_frames(primary)) if primary is not None else None)
            != row["primary_bounds"]
        ):
            raise ValueError(
                f"Replay changed the published C3 reference: {episode.clip.key}"
            )


def score(episodes, oracle, scoring):
    known, time_at = scoring["known"], scoring["time_at"]
    predicted = prediction_rows(episodes)
    assignments = scoring["match_points"](oracle, predicted)
    points, attempts = [], []
    for i, ref in enumerate(oracle):
        actual = predicted[assignments[i][0]] if i in assignments else None
        outcome = actual["point"].outcome if actual else None
        opening, terminal = ref["opening"], ref["terminal"]
        actual_tries = actual["attempts"] if actual else []
        err = (
            actual_tries[0][0] - opening
            if actual_tries and opening is not None
            else None
        )
        points.append(
            {
                "clip_id": ref["clip_id"],
                "split": ref["split"],
                "predicted": [actual["clip_id"], actual["point_key"]]
                if actual
                else None,
                "iou": assignments[i][1] if actual else None,
                "start_error_sec": actual["interval"][0] - opening
                if actual and opening is not None
                else None,
                "end_error_sec": actual["end"] - terminal
                if actual and terminal is not None
                else None,
                "reference_opening_sec": opening,
                "opening_error_sec": err,
                "opening_serve_matched": err is not None
                and abs(err) <= SERVE_MATCH_WINDOW_S,
                "server_side": (
                    outcome.server_side if outcome else None,
                    known(ref["server_side"]),
                ),
                "terminal_cause": (
                    known(outcome.terminal_cause) if outcome else None,
                    known(ref["truth"]["terminal_cause"]),
                ),
                "winner_side": (
                    outcome.winner_side if outcome else None,
                    known(ref["truth"]["winner_side"]),
                ),
                "winner_team": (
                    actual["teams"]["winner_team"] if actual else None,
                    known(ref["truth"]["winner_team"]),
                ),
            }
        )
        centers = [time_at(ref, row["reference_frame"]) for row in ref["attempts"]]
        paired = match_serves(
            [None if t is None else round(t * 1_000_000) for t in centers],
            [round(t * 1_000_000) for t, _ in actual_tries],
            round(SERVE_MATCH_WINDOW_S * 1_000_000),
        )
        for j, row in enumerate(ref["attempts"]):
            time, attempt = actual_tries[paired[j]] if j in paired else (None, None)
            number, _, result, fault = row["reference"]
            attempts.append(
                {
                    "clip_id": ref["clip_id"],
                    "split": ref["split"],
                    "reference_time_sec": centers[j],
                    "predicted_time_sec": time,
                    "number": (
                        known(attempt.serve_number) if attempt else None,
                        known(number),
                    ),
                    "result": (
                        known(attempt.result) if attempt else None,
                        known(result),
                    ),
                    "fault_cause": (attempt.fault_cause if attempt else None, fault),
                }
            )
    overall = scoring["with_prediction_counts"](
        scoring["summarize"](points, attempts),
        len(predicted),
        sum(len(p["attempts"]) for p in predicted),
    )
    overall["winner_side"] = scoring["_accuracy"]([r["winner_side"] for r in points])
    reference_tries = [
        (clip["clip_id"], time_at(clip, row["reference_frame"]))
        for clip in oracle
        for row in clip["attempts"]
    ]
    observed_tries = [
        (point["clip_id"], time) for point in predicted for time, _ in point["attempts"]
    ]
    global_pairs = match_serves(
        [None if t is None else round(t * 1_000_000) for _, t in reference_tries],
        [round(t * 1_000_000) for _, t in observed_tries],
        round(SERVE_MATCH_WINDOW_S * 1_000_000),
    )
    return {
        "overall": overall,
        "points": points,
        "attempts": attempts,
        "point_hold_reasons": dict(
            Counter(p["point"].outcome.hold_reason or "resolved" for p in predicted)
        ),
        "stream_counts": contact_counts(
            r for episode in episodes for r in episode.stream.events
        ),
        "global_attempt_matches": [
            {
                "reference_clip": reference_tries[i][0],
                "reference_sec": reference_tries[i][1],
                "prediction_clip": observed_tries[j][0],
                "prediction_sec": observed_tries[j][1],
            }
            for i, j in sorted(global_pairs.items())
        ],
        "ball_valid_frames": sum(
            int(episode.observed.arrays["ball_3d_valid"].sum()) for episode in episodes
        ),
        "frames": sum(episode.observed.frames for episode in episodes),
    }


def contact_counts(events):
    events = list(events)
    return {
        "all": dict(Counter(row.contact.kind for row in events)),
        "eligible": dict(
            Counter(row.contact.kind for row in events if row.statistical_eligible)
        ),
    }


def contact_evidence(episode, event, gap_ranges):
    frame = event.frame
    scene, arrays = episode.observed.hitter_scene(), episode.observed.arrays
    hitter = estimate_hitter(scene, frame=frame, frame_uncertainty=0, court_side=0)
    neighborhood = hitter.evidence_json["window_frames"]
    return {
        "frame": frame,
        "time": episode.time(frame),
        "id": event.source_event_id,
        "kind": event.kind,
        "subtype": event.subtype,
        "court_side": event.court_side,
        "ball_valid_at_contact": bool(arrays["ball_3d_valid"][frame]),
        "ball_valid_in_search": len(hitter.evidence_json["ball_valid_frames"]),
        "search_frames": len(neighborhood),
        "motion_observed_in_search": len(
            hitter.evidence_json["motion_observed_frames"]
        ),
        "valid_players_at_contact": int(arrays["player_valid"][:, frame].sum()),
        "valid_wrists_at_contact": int(
            arrays["player_kp_3d_vis"][:, frame, [9, 10]].sum()
        ),
        "hitter_decision": hitter.resolution_status,
        "hitter_reason": hitter.rejection_reason,
        "best_hitter_contact": hitter.evidence_json["best_contact"],
        "next_ball_gap": next(
            (list(bounds) for bounds in gap_ranges if bounds[1] > frame + 1), None
        ),
        "s3": [
            {
                key: row[key]
                for key in ("court_side", "scoring_team", "resolution_status")
            }
            for row in episode.pairs
            if row["start_frame"] <= frame < row["end_frame"]
        ],
    }


def diagnose(episodes, originals, oracle, profile):
    rows = []
    for episode in episodes:
        clip, arrays = episode.clip, episode.observed.arrays
        contacts = rule_contacts(episode.stream, episode.observed.fps)
        candidates = serve_candidates(
            episode.observed.hitter_scene(), contacts, profile
        )
        eligible_shots = [
            row.contact.frame
            for row in episode.stream.events
            if row.contact.kind == "shot" and row.statistical_eligible
        ]
        segments = segment_points(
            episode.observed.frames, eligible_shots, candidates, episode.observed.fps
        )
        gap_ranges = coverage_intervals(~arrays["ball_3d_valid"])
        holds = []
        for point in episode.points:
            events = {event.source_event_id: event for event in point.events}
            ids = tuple(
                dict.fromkeys(
                    (
                        *point.outcome.evidence_event_ids,
                        *(a.source_event_id for a in point.outcome.serve_attempts),
                    )
                )
            )
            holds.append(
                {
                    "point_key": point.point_key,
                    "hold_reason": point.outcome.hold_reason,
                    "segment": point.segment.to_record(),
                    "contacts": [
                        contact_evidence(episode, events[event_id], gap_ranges)
                        for event_id in ids
                    ],
                    "attempts": [
                        {
                            "source_event_id": a.source_event_id,
                            "result": a.result,
                            "hold_reason": a.hold_reason,
                        }
                        for a in point.outcome.serve_attempts
                    ],
                }
            )
        coverage_near_reference = []
        for ref in oracle:
            t = ref["opening"]
            if t is None or not clip.start <= t < clip.end:
                continue
            near = np.abs(clip.times - t) <= SERVE_MATCH_WINDOW_S
            coverage_near_reference.append(
                {
                    "clip": ref["clip_id"],
                    "reference_sec": t,
                    "frames": int(near.sum()),
                    "valid_ball_frames": int(arrays["ball_3d_valid"][near].sum()),
                    "eligible_shots": sum(
                        bool(near[frame]) for frame in eligible_shots
                    ),
                    "serve_candidates": sum(
                        bool(near[frame]) for frame, _ in candidates
                    ),
                }
            )
        rows.append(
            {
                "window": clip.key,
                "c6_contacts": contact_counts(episode.stream.events),
                "v5_contacts_in_window": contact_counts(
                    event
                    for other in originals
                    for event in other.stream.events
                    if clip.start <= other.time(event.contact.frame) < clip.end
                ),
                "frames": episode.observed.frames,
                "ball_valid_frames": int(arrays["ball_3d_valid"].sum()),
                "longest_missing_frames": max(
                    (end - start for start, end in gap_ranges), default=0
                ),
                "missing_intervals": gap_ranges,
                "serve_candidates": candidates,
                "before_continuation": [p.to_record() for p in segments],
                "reference_openings": coverage_near_reference,
                "holds": holds,
                "s3_intervals": [
                    {
                        key: r[key]
                        for key in (
                            "start_frame",
                            "end_frame",
                            "court_side",
                            "scoring_team",
                            "resolution_status",
                        )
                    }
                    for r in episode.pairs
                ],
            }
        )
    return rows


def read_refined(windows, directory):
    receipt = load_json(directory / "receipt.json")
    if (
        receipt["manifest_sha256"] != C6_PIN
        or receipt["checkpoint_sha256"] != CHECKPOINT_PIN
    ):
        raise ValueError("Refiner receipt has a different release or checkpoint")
    observed_only, filled = [], []
    for window in windows:
        row = receipt["clips"][window.key]
        archive = directory / row["path"]
        if dual_sha256(archive) != row["sha256"]:
            raise ValueError(f"Changed refiner prediction: {window.key}")
        with np.load(archive, allow_pickle=False) as result:
            positions, valid = result["ball_3d"], result["ball_3d_valid"]
        if not np.array_equal(valid, window.observed.arrays["ball_3d_valid"]):
            raise ValueError(f"Refiner timeline differs: {window.key}")
        observed_only.append(with_ball(window, positions, valid))
        first, last = np.flatnonzero(valid)[[0, -1]]
        fill = np.zeros_like(valid)
        fill[first : last + 1] = True
        filled.append(with_ball(window, positions, fill))
    return observed_only, filled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "pilot",
        "v5",
        "reference",
        "c3-report",
        "c3-db-export",
        "terminal-gt",
        "scorer",
        "output",
    ):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--refined", type=Path)
    args = parser.parse_args()
    began = perf_counter()
    if POINT_INFERENCE_VERSION != "analytics.point_rule.v3":
        raise ValueError("Use the frozen C3 rule version")
    windows, clips, sample = load_trial(args.pilot, args.v5, args.reference)
    scoring = run_path(str(args.scorer))
    c3_rows = scoring["load_c3_baseline"](
        args.c3_report, "observed", load_json(args.reference)
    )
    gt = {p["clip_id"]: p for p in checked_json(args.terminal_gt, GT_PIN)["points"]}
    oracle = reference_rows(sample, c3_rows, gt, scoring["time_at"])
    c6_export = checked_json(args.pilot / "analytics/data.json", C6_DB_PIN)
    c3_pairs = pair_rows(checked_json(args.c3_db_export, C3_DB_PIN))
    c6_pairs = pair_rows(c6_export)
    profile = resolve_profile(dataset_id="meiji_4cam", sport_type="soft_tennis")
    c3_native = replay(clips, [c.observed for c in clips], c3_pairs, profile)
    verify_v5_native(c3_native, c3_rows)
    c6_native = replay(windows, [c.observed for c in windows], c6_pairs, profile)
    verify_native(c6_native, c6_export)
    ball_on_v5 = [transferred_ball(clip, windows) for clip in clips]
    ball_on_c6 = [transferred_ball(window, clips) for window in windows]
    conditions = {
        "v5_native": c3_native,
        "c6_native": c6_native,
        "v5_with_c6_ball": replay(
            clips,
            [
                with_ball(c, b, v)
                for c, (b, v, _) in zip(clips, ball_on_v5, strict=True)
            ],
            c3_pairs,
            profile,
        ),
        "c6_with_v5_ball": replay(
            windows,
            [
                with_ball(c, b, v)
                for c, (b, v, _) in zip(windows, ball_on_c6, strict=True)
            ],
            c6_pairs,
            profile,
        ),
        "v5_ball_on_c6_valid": replay(
            clips,
            [
                with_ball(
                    c,
                    c.observed.arrays["ball_3d"],
                    v & c.observed.arrays["ball_3d_valid"],
                )
                for c, (_, v, _) in zip(clips, ball_on_v5, strict=True)
            ],
            c3_pairs,
            profile,
        ),
    }
    if args.refined:
        kept, filled = read_refined(windows, args.refined)
        conditions.update(
            c6_refiner_coordinate_only=replay(windows, kept, c6_pairs, profile),
            c6_refiner_fill_interior=replay(windows, filled, c6_pairs, profile),
        )
    evaluations = {
        name: score(items, oracle, scoring) for name, items in conditions.items()
    }
    wall = perf_counter() - began
    write_json_atomic(
        args.output,
        {
            "schema": "i2961_input_swap_v1",
            "point_rule": POINT_INFERENCE_VERSION,
            "input_clock": "metadata_nearest_frame_without_interpolation",
            "conditions": evaluations,
            "window_diagnosis": diagnose(c6_native, c3_native, oracle, profile),
            "v5_frames_in_c6_window": sum(int(a.sum()) for _, _, a in ball_on_v5),
            "c6_frames_in_v5_clip": sum(int(a.sum()) for _, _, a in ball_on_c6),
            "wall_seconds_before_diagnosis": wall,
        },
    )
    for name, report in evaluations.items():
        row = report["overall"]
        print(
            name,
            "points",
            row["matched_points"],
            "start",
            row["opening_serve"]["matched"],
            "attempts",
            row["attempts"]["matched"],
            "terminal",
            row["terminal_cause"]["correct"],
            "team",
            row["winner_team"]["correct"],
            flush=True,
        )


if __name__ == "__main__":
    main()
