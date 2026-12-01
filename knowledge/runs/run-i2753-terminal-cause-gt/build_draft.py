"""Assemble the visual observations and the confirmed score ledger into the draft."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args

from gt_inputs import CAMERAS, MEIJI, ROOT, read_inputs

from src.tennis_scene.analytics.ingest.score_adapter import POINT_KEY, ScoredClip
from src.tennis_scene.analytics.ingest.v4_reader import SERVE_SUBTYPES, V4Event
from src.tennis_scene.analytics.metrics import TerminalCause

CAUSES = get_args(TerminalCause)
DETAILS = {
    "unreturned": ("serve_ace", "rally_untouched"),
    "other": (
        "body_hit",
        "double_hit",
        "net_touch",
        "serve_volleyed_before_bounce",
        "failed_to_clear_no_net",
        "interference",
        "carry",
        "racket_frame",
        "fixture_contact",
        "wrong_receiver",
    ),
}
UNDETERMINED = (
    "view_occluded",
    "clip_truncated",
    "line_unclear",
    "net_contact_unclear",
    "contact_unclear",
    "point_boundary_unclear",
    "terminal_event_missing",
)
FAULT_CAUSES = ("net", "long", "wide", "long_wide", "other")
PROTOCOL = "knowledge/runs/run-i2753-terminal-cause-gt/README.md"
OUT_DIR = MEIJI / "point_outcome_gt"
DRAFT_NAME = "terminal_cause_gt.draft.v1.json"
CAUSE_REQUIRED = ("net_error", "out_long", "out_wide", "out_both", "double_fault")


@dataclass(frozen=True)
class Observation:
    cause: str
    detail: str | None
    undetermined: str | None
    confidence: str
    contact: str | None
    terminal: str | None
    cameras: tuple[str, ...]
    frames: tuple[int, ...]
    observation: str
    review_reason: str | None


def optional(value: str) -> str | None:
    return None if value == "-" else value


def source_id(value: str) -> str | None:
    return f"e{value}" if value != "-" else None


def read_observations(path: Path) -> dict[str, Observation]:
    observations = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            clip_id = f"video_000/clip_{row['clip']}"
            if clip_id in observations:
                raise ValueError(f"Repeated observation for {clip_id}")
            observations[clip_id] = Observation(
                row["cause"],
                optional(row["detail"]),
                optional(row["undetermined"]),
                row["confidence"],
                source_id(row["contact"]),
                source_id(row["terminal"]),
                tuple(f"cam{part}" for part in row["cameras"].split(",")),
                tuple(int(frame) for frame in row["frames"].split(",")),
                row["observation"].strip(),
                optional(row["review_reason"].strip()),
            )
    return observations


def read_service_observations(
    path: Path,
) -> dict[str, dict[str, tuple[str, str | None]]]:
    observed: dict[str, dict[str, tuple[str, str | None]]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            clip_id = f"video_000/clip_{row['clip']}"
            attempts = observed.setdefault(clip_id, {})
            event_id = f"e{row['event']}"
            if event_id in attempts:
                raise ValueError(f"Repeated serve observation: {clip_id}/{event_id}")
            result, fault = row["result"], optional(row["fault_cause"])
            if result not in ("in", "fault", "let", "unknown") or (
                fault is not None and (result != "fault" or fault not in FAULT_CAUSES)
            ):
                raise ValueError(f"Invalid serve observation: {clip_id}/{event_id}")
            attempts[event_id] = (result, fault)
    return observed


def serve_attempts(
    clip: ScoredClip,
    observation: Observation,
    observed: dict[str, tuple[str, str | None]],
) -> list[dict[str, Any]]:
    events = [event for event in clip.v4.events if event.in_point]
    serves = [event for event in events if event.subtype in SERVE_SUBTYPES]
    if not set(observed) <= {event.source_event_id for event in serves}:
        raise ValueError(
            f"{clip.v4.clip_id}: service observation does not refer to a V4 serve"
        )
    attempts = []
    complete_start = bool(serves and serves[0].frame > 0)
    number = 1 if complete_start else None
    replay = 0 if complete_start else None
    for index, serve in enumerate(serves):
        end = (
            serves[index + 1].frame
            if index + 1 < len(serves)
            else clip.v4.clip.num_frames
        )
        following = [event for event in events if serve.frame < event.frame < end]
        side = signed_side(serve)
        first_bounce = next(
            (event.frame for event in following if event.kind == "bounce"), end
        )
        returned = side is not None and any(
            event.kind == "shot"
            and event.court_side == -side
            and event.frame > first_bounce
            for event in following
        )
        ace = (
            observation.detail == "serve_ace"
            and observation.contact == serve.source_event_id
        )
        if serve.source_event_id in observed:
            result, fault = observed[serve.source_event_id]
        elif returned or ace:
            result, fault = "in", None
        else:
            result, fault = "unknown", None
        attempts.append(
            {
                "serve_number": number,
                "replay_index": replay,
                "result": result,
                "fault_cause": fault,
                "source_event_id": serve.source_event_id,
            }
        )
        if result == "let":
            replay = replay + 1 if replay is not None else None
        elif result == "fault" and number == 1:
            number, replay = 2, 0
        elif result == "unknown":
            number, replay = None, None
        elif index + 1 < len(serves):
            raise ValueError(
                f"{clip.v4.clip_id}: a completed serve is followed by another serve"
            )
    return attempts


def check_observation(clip: ScoredClip, observation: Observation) -> None:
    if observation.cause not in CAUSES or observation.confidence not in ("high", "low"):
        raise ValueError(f"{clip.v4.clip_id}: invalid cause or confidence")
    if observation.detail not in DETAILS.get(observation.cause, (None,)):
        raise ValueError(f"{clip.v4.clip_id}: invalid detail for {observation.cause}")
    if (observation.cause == "unknown") != (observation.undetermined is not None):
        raise ValueError(f"{clip.v4.clip_id}: unknown cause requires a reason")
    if observation.undetermined is not None and (
        observation.undetermined not in UNDETERMINED or observation.confidence != "low"
    ):
        raise ValueError(f"{clip.v4.clip_id}: invalid unknown cause")
    if (observation.confidence == "low") != bool(observation.review_reason):
        raise ValueError(f"{clip.v4.clip_id}: low confidence requires a review reason")
    if not observation.observation or not set(observation.cameras) <= set(CAMERAS):
        raise ValueError(f"{clip.v4.clip_id}: invalid visual evidence")
    if tuple(sorted(set(observation.frames))) != observation.frames or not all(
        0 <= frame < clip.v4.clip.num_frames for frame in observation.frames
    ):
        raise ValueError(f"{clip.v4.clip_id}: invalid evidence frame indices")


def build_point(
    clip: ScoredClip,
    observation: Observation,
    observed_serves: dict[str, tuple[str, str | None]],
    model: str,
) -> dict[str, Any]:
    check_observation(clip, observation)
    events = {event.source_event_id: event for event in clip.v4.events}
    contact = events[observation.contact] if observation.contact is not None else None
    terminal = (
        events[observation.terminal] if observation.terminal is not None else None
    )
    if contact is not None and contact.kind != "shot":
        raise ValueError(f"{clip.v4.clip_id}: deciding event is not a racket contact")
    if contact is not None and terminal is not None and terminal.frame < contact.frame:
        raise ValueError(f"{clip.v4.clip_id}: terminal frame precedes deciding contact")
    if (
        observation.cause in CAUSE_REQUIRED
        and observation.confidence == "high"
        and terminal is None
    ):
        raise ValueError(f"{clip.v4.clip_id}: missing V4 terminal event")
    attempts = serve_attempts(clip, observation, observed_serves)
    if observation.cause == "double_fault" and (
        len(attempts) < 2
        or attempts[-1]["source_event_id"] != observation.contact
        or [(a["serve_number"], a["result"]) for a in attempts if a["result"] != "let"]
        != [(1, "fault"), (2, "fault")]
    ):
        raise ValueError(
            f"{clip.v4.clip_id}: double fault requires both failed attempts"
        )
    score = clip.confirmed
    server_sides = {
        event.court_side
        for event in events.values()
        if event.in_point
        and event.subtype in SERVE_SUBTYPES
        and event.court_side in (-1, 1)
    }
    if (
        score is None
        or score.server not in ("A", "B")
        or score.winner not in ("A", "B")
        or len(server_sides) != 1
    ):
        raise ValueError(f"{clip.v4.clip_id}: unresolved side/team correspondence")
    server_side = server_sides.pop()
    assert server_side in (-1, 1)
    winner_side = server_side if score.winner == score.server else -server_side
    contact_side = signed_side(contact)
    visual_winner = None
    if contact_side is not None:
        if observation.cause == "unreturned":
            visual_winner = contact_side
        elif observation.cause in CAUSE_REQUIRED or observation.detail in (
            "failed_to_clear_no_net",
            "double_hit",
            "racket_frame",
            "carry",
            "wrong_receiver",
        ):
            visual_winner = -contact_side
    conflict = visual_winner is not None and visual_winner != winner_side
    if conflict and observation.confidence != "low":
        raise ValueError(f"{clip.v4.clip_id}: side conflict needs human review")
    rationale = (
        f"{observation.observation} 手動得点は {score.winner} ({winner_side:+d}Y)。"
    )
    if visual_winner is not None:
        rationale += f" 映像判定の得点側は {visual_winner:+d}Y。"
    if observation.review_reason:
        rationale += f" 確認点は「{observation.review_reason}」。"
    return {
        "clip_id": clip.v4.clip_id,
        "point_key": POINT_KEY,
        "match_point_key": clip.match_point_key,
        "terminal_cause": observation.cause,
        "cause_detail": observation.detail,
        "undetermined_reason": observation.undetermined,
        "deciding_contact_event_id": observation.contact,
        "deciding_contact_side": contact_side,
        "winner_side": winner_side,
        "winner_team": score.winner,
        "terminal_event_id": observation.terminal,
        "terminal_frame": terminal.frame if terminal is not None else None,
        "terminal_time_s": terminal.frame / clip.v4.clip.fps
        if terminal is not None
        else None,
        "serve_attempts": attempts,
        "confidence": observation.confidence,
        "rationale": rationale,
        "evidence": {
            "cameras": list(observation.cameras),
            "frames": list(observation.frames),
        },
        "provenance": "ai_draft",
        "reviewer": f"ai:{model}",
        "winner_consistency": "conflict" if conflict else "consistent",
    }


def signed_side(event: V4Event | None) -> int | None:
    return (
        event.court_side if event is not None and event.court_side in (-1, 1) else None
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--service-observations", type=Path, required=True)
    parser.add_argument("--model", default="gpt-6.2-sol")
    args = parser.parse_args()

    scored = read_inputs(args.data_root)
    observations = read_observations(args.observations)
    services = read_service_observations(args.service_observations)
    clips = sorted(scored.clips, key=lambda clip: clip.v4.clip_id)
    expected = {clip.v4.clip_id for clip in clips}
    if expected != observations.keys() or not services.keys() <= expected:
        raise ValueError(
            f"Observation inventory mismatch (missing={sorted(expected - observations.keys())}, "
            f"extra={sorted((observations.keys() | services.keys()) - expected)})"
        )
    points = [
        build_point(
            clip,
            observations[clip.v4.clip_id],
            services.get(clip.v4.clip_id, {}),
            args.model,
        )
        for clip in clips
    ]
    document = {
        "schema": "tennis_point_outcome_gt",
        "version": 1,
        "dataset_id": scored.release.dataset_id,
        "video_id": scored.release.video_id,
        "inputs": {
            "v4_manifest_sha256": scored.release.manifest_sha256,
            "projects_sha256": scored.projects_sha256,
        },
        "protocol": PROTOCOL,
        "points": points,
    }
    path = args.data_root.resolve() / OUT_DIR / DRAFT_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(".json.new")
    staged.write_text(
        json.dumps(document, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    staged.replace(path)
    for split in ("all", "train", "val", "test"):
        subset = [
            point
            for point, clip in zip(points, clips, strict=True)
            if split == "all" or clip.v4.split == split
        ]
        print(
            split,
            len(subset),
            dict(Counter(point["terminal_cause"] for point in subset)),
            dict(Counter(point["confidence"] for point in subset)),
        )
    for key in ("winner_consistency", "undetermined_reason"):
        print(key, dict(Counter(point[key] for point in points)))
    print(path)


if __name__ == "__main__":
    main()
