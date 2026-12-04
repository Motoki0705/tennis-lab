# build_reference.py

````python
"""Freeze the human-reviewed Meiji terminal-cause labels using the C1 rules."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any

from build_draft import OUT_DIR, Observation, build_point
from finalize_gt import freeze
from gt_inputs import read_inputs

from src.tennis_scene.analytics.ingest.score_adapter import ScoredClip

V1_SHA256 = "6e95776e4fb5aefbc3faa105898d2a65d32497842e59e87beb099c15d8abca02"
REVIEW_SHA256 = "8e9fd0c67f5ce92e0a12d58b97bb4fb37a35eca5979da2099bccf78df681b06e"
TARGETS_SHA256 = "cc0dd4ea44568a7e149be7de6a4b3033408b2c80c2cb33b7f86ff6676d0b1a49"
REVIEW_DATE = "2026-12-05"
FIELDS = (
    "terminal_cause",
    "cause_detail",
    "undetermined_reason",
    "deciding_contact_event_id",
    "terminal_event_id",
)
WINNER_CONFLICT = "video_000/clip_006"
LONG_OUT = "video_000/clip_028"
DOUBLE_FAULT = "video_000/clip_041"
Row = dict[str, Any]


def read_pinned(path: Path, expected: str) -> Any:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return json.loads(raw)


def reviewed_point(
    clip: ScoredClip, original: Row, decision: Row | None, reviewer: str,
) -> Row:
    clip_id = clip.v4.clip_id
    fields = {name: original[name] for name in FIELDS}
    attempts = {
        attempt["source_event_id"]: (attempt["result"], attempt["fault_cause"])
        for attempt in original["serve_attempts"]
    }
    note = None
    if decision is not None and clip_id != WINNER_CONFLICT:
        fields = {name: decision[name] for name in FIELDS}
    if clip_id == LONG_OUT:
        fields["terminal_event_id"] = "e021"
        note = "確認画面が原因の変更で終端を空にしたため、親が着地の唯一の候補 e021 を補った。"
    if clip_id == DOUBLE_FAULT:
        fields["deciding_contact_event_id"] = "e011"
        attempts = {"e001": ("fault", None), "e011": ("fault", None)}
        second_serve = next(event for event in clip.v4.events if event.source_event_id == "e011")
        events = tuple(
            replace(event, in_point=False) if event.frame > second_serve.frame else event
            for event in clip.v4.events
        )
        clip = replace(clip, v4=replace(clip.v4, events=events))
        note = "e001 と e011 はフォルト。C1 の規則に従い、第2サーブ e011 を決め手とした。"

    confidence = original["confidence"]
    observation = Observation(
        cause=fields["terminal_cause"],
        detail=fields["cause_detail"],
        undetermined=fields["undetermined_reason"],
        confidence=confidence,
        contact=fields["deciding_contact_event_id"],
        terminal=fields["terminal_event_id"],
        cameras=tuple(original["evidence"]["cameras"]),
        frames=tuple(original["evidence"]["frames"]),
        observation=f"{REVIEW_DATE} の確認で終了原因を {fields['terminal_cause']} とした。",
        review_reason="初版の信頼度を引き継いだ。" if confidence == "low" else None,
    )
    checked = build_point(clip, observation, attempts, "gpt-6.2-sol")
    for key in ("clip_id", "point_key", "match_point_key", "winner_team", "winner_side"):
        if checked[key] != original[key] or (decision is not None and key in decision and decision[key] != original[key]):
            raise ValueError(f"{clip_id}: point identity or winner differs ({key})")
    if checked["winner_consistency"] != "consistent":
        raise ValueError(f"{clip_id}: C1 visual winner disagrees with the ledger")
    if clip_id != DOUBLE_FAULT and checked["serve_attempts"] != original["serve_attempts"]:
        raise ValueError(f"{clip_id}: serve attempts differ from v1")
    if not all(checked[name] == value for name, value in fields.items()):
        raise ValueError(f"{clip_id}: C1 changed the accepted cause or event")
    changed = any(original[name] != value for name, value in fields.items())
    if not changed:
        for key in ("deciding_contact_side", "terminal_frame", "terminal_time_s"):
            if checked[key] != original[key]:
                raise ValueError(f"{clip_id}: C1 derived evidence disagrees with v1 ({key})")
    if decision is None:
        return original
    point = checked if changed else original.copy()
    point["provenance"] = "human_corrected" if changed else "human_reviewed"
    point["reviewer"] = reviewer
    if note is not None:
        point["review_resolution"] = note
    if clip_id == WINNER_CONFLICT:
        point["review_conflict"] = {
            "reason": "reviewed_winner_disagrees_with_ledger",
            "status": "pending_human_review",
            "reviewed": {name: decision[name] for name in FIELDS},
            "ledger_winner": {"team": original["winner_team"], "side": original["winner_side"]},
            "explanation": "−Y の e015 が触れられずに決まったなら得点側は −Y。台帳の得点側は B（+Y）。",
        }
    return point


def build_reference(data_root: Path, review_path: Path, targets_path: Path) -> Row:
    directory = data_root / OUT_DIR
    original = read_pinned(directory / "terminal_cause_gt.v1.json", V1_SHA256)
    review = read_pinned(review_path, REVIEW_SHA256)
    targets = read_pinned(targets_path, TARGETS_SHA256)
    if (
        review["schema"] != "tennis_point_outcome_review"
        or review["version"] != 2
        or review["reference_sha256"] != V1_SHA256
        or review["targets_sha256"] != TARGETS_SHA256
    ):
        raise ValueError("Review metadata disagrees with the frozen inputs")
    reviewer_id = review["reviewer_id"]
    if not isinstance(reviewer_id, str) or not reviewer_id.strip():
        raise ValueError("Review requires a reviewer ID")
    reviewer = reviewer_id if reviewer_id.startswith("human:") else f"human:{reviewer_id}"
    decisions = {row["clip_id"]: row for row in review["points"]}
    if (
        len(decisions) != len(review["points"])
        or len(decisions) != len(targets) or len(decisions) != 37
        or decisions.keys() != {f"{original['video_id']}/{row['clip']}" for row in targets}
    ):
        raise ValueError("Expected a review decision for each of the frozen 37 targets")

    video = read_inputs(data_root)
    if original["inputs"] != {
        "v4_manifest_sha256": video.release.manifest_sha256,
        "projects_sha256": video.projects_sha256,
    }:
        raise ValueError("The v1 reference points to different V4 or score inputs")
    clips = {clip.v4.clip_id: clip for clip in video.clips}
    if (
        len(clips) != len(original["points"]) or len(clips) != 69
        or clips.keys() != {point["clip_id"] for point in original["points"]}
        or not decisions.keys() <= clips.keys()
    ):
        raise ValueError("Expected all 69 frozen point identities")
    for target in targets:
        if clips[f"{original['video_id']}/{target['clip']}"].v4.split != target["split"]:
            raise ValueError("A review target does not match the frozen split")
    points = [
        reviewed_point(clips[point["clip_id"]], point, decisions.get(point["clip_id"]), reviewer)
        for point in original["points"]
    ]
    pending = [point["clip_id"] for point in points if point["terminal_cause"] == "unknown"]
    if pending != [WINNER_CONFLICT]:
        raise ValueError("Expected only clip_006 to have an unknown cause")
    document = {
        **original,
        "version": 2,
        "review": {
            "date": REVIEW_DATE,
            "reviewer_id": reviewer_id,
            "reference_sha256": V1_SHA256,
            "result_sha256": REVIEW_SHA256,
            "targets_sha256": TARGETS_SHA256,
        },
        "points": points,
    }
    raw = (json.dumps(document, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    freeze(directory / "terminal_cause_gt.v2.json", raw)
    return {
        "sha256": sha256(raw).hexdigest(),
        "v1_sha256": V1_SHA256,
        "validated_points": len(points),
        "provenance": dict(Counter(point["provenance"] for point in points)),
        "changed_causes": [point["clip_id"] for point in points if point["provenance"] == "human_corrected"],
        "pending_human_review": pending,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_reference(args.data_root, args.review, args.targets), indent=2))


if __name__ == "__main__":
    main()

````
