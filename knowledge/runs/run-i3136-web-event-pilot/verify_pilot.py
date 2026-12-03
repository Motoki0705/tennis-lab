"""Check the frozen #3136 inputs, successful attempts and all review-video timestamps."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

import av

INVENTORY_SHA256 = "35c710a44766c87fdab33a40d910160ee3cf33ddafda45833a280ff0726740d1"
MANIFEST_SHA256 = "9f0bfcaa09efce57de408ddd3504cadab9730487bac9289acac176b56f4e6696"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check_hash(path: Path, expected: str) -> Path:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    require(actual == expected, f"SHA-256 differs for {path}")
    return path


def document(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_bytes())
    require(isinstance(value, dict), f"Expected a JSON object at {path}")
    return value


def reference(root: Path, info: dict[str, str]) -> Path:
    return check_hash(root / info["path"], info["sha256"])


def review_session(root: Path, info: dict[str, str]) -> str:
    final = reference(root, info)
    attempt = document(final.parent / "result.json")
    runtime = attempt["runtime"]
    require(attempt["result"] == "completed" and attempt["exit_code"] == 0, str(final))
    require(runtime["effective"]["model"]["value"] == "gpt-6.2-sol", str(final))
    check_hash(final.with_name("prompt.md"), attempt["prompt_sha256"])
    check_hash(
        final.with_name("output-schema.json"), attempt["contract"]["json_schema_sha256"]
    )
    session: str = runtime["session_id"]
    require(bool(session), f"Missing session ID for {final}")
    return session


def verify(source: Path, store: Path, pilot: Path) -> dict[str, Any]:
    inventory = document(check_hash(pilot / "inventory.json", INVENTORY_SHA256))
    manifest = document(check_hash(pilot / "manifest.json", MANIFEST_SHA256))
    report = document(reference(pilot, manifest["report"]))
    plan = document(reference(pilot, manifest["plan"]))
    reference(pilot, manifest["execution_revision"])
    reference(pilot, manifest["labels_schema_file"])
    check_hash(store / "metadata.json", inventory["ball_store_metadata_sha256"])
    rows = {row["clip_id"]: row for row in inventory["clips"]}
    require(len(rows) == inventory["clip_count"] == 1034, "Wrong inventory clip count")
    splits: dict[str, str] = {}
    for row in rows.values():
        check_hash(source / row["ball_annotation"], row["ball_annotation_sha256"])
        check_hash(source / row["prepared_manifest"], row["prepared_manifest_sha256"])
        require(
            splits.setdefault(row["youtube_id"], row["split"]) == row["split"],
            f"Video crosses splits: {row['youtube_id']}",
        )
    require(len(splits) == 207, "Wrong number of source videos")
    require(
        Counter(row["split"] for row in rows.values()) == inventory["split_clips"],
        "Invalid split counts",
    )
    require(
        Counter(splits.values()) == inventory["split_videos"],
        "Invalid video split counts",
    )
    clips = manifest["clips"]
    require(
        len(clips) == len({row["channel"] for row in clips}) == 8,
        "Pilot channel coverage",
    )
    require(
        {row["clip_id"] for row in clips} == set(plan["clip_ids"]),
        "Pilot plan mismatch",
    )
    require(
        not report["failures"] and report["completed_clips"] == 8, "Incomplete campaign"
    )
    require(
        manifest["guide_version"] == "tennis-v4-guide.v1", "Unexpected guide version"
    )
    sessions: set[str] = set()
    labels_count = 0
    frames_count = 0
    for entry in clips:
        row = rows[entry["clip_id"]]
        require(
            (entry["youtube_id"], entry["split"]) == (row["youtube_id"], row["split"]),
            row["clip_id"],
        )
        labels = document(reference(pilot, entry["labels"]))
        reference(pilot, entry["evidence"])
        for stage in ("primary", "audit", "adjudication"):
            session = review_session(pilot, entry[stage])
            require(
                session not in sessions,
                f"Review session reused: {stage} {row['clip_id']}",
            )
            sessions.add(session)
        for info in entry.get("normalization", []):
            reference(pilot, info)
        require(
            labels["clip_id"] == row["clip_id"] and labels["split"] == row["split"],
            row["clip_id"],
        )
        require(
            labels["source_ball_annotation_sha256"] == row["ball_annotation_sha256"],
            row["clip_id"],
        )
        prepared = document(source / row["prepared_manifest"])
        base = Fraction(prepared["time_base"])
        expected = [
            (frame["clip_pts"] * base, frame["duration_pts"] * base)
            for frame in prepared["frames"]
        ]
        with av.open(str(reference(pilot, entry["overlay"]))) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 2
            actual = [
                (frame.pts * frame.time_base, frame.duration * frame.time_base)
                for frame in container.decode(stream)
            ]
        require(
            actual == expected, f"Overlay PTS or duration differs for {row['clip_id']}"
        )
        frames_count += len(actual)
        for event in [*labels["events"], *labels["excluded_events"]]:
            index = event["frame"]
            require(
                0 <= index < len(expected),
                f"Invalid contact frame for {row['clip_id']}",
            )
            frame = prepared["frames"][index]
            require(
                event["sport"] == "tennis"
                and event["clip_pts"] == frame["clip_pts"]
                and event["source_pts"] == frame["source_pts"]
                and event["source_frame"] == frame["source_frame_index"]
                and event["time_seconds"] == float(expected[index][0]),
                f"Contact differs from prepared timeline for {row['clip_id']}",
            )
        require(
            Counter(event["subtype"] for event in labels["events"])
            == entry["subtypes"],
            row["clip_id"],
        )
        require(len(labels["excluded_events"]) == entry["excluded"], row["clip_id"])
        require(len(labels["unlabelable"]) == entry["unlabelable"], row["clip_id"])
        labels_count += len(labels["events"])
    require(labels_count == 121, "Unexpected number of adopted contacts")
    return {
        "inventory_clips": len(rows),
        "inventory_videos": len(splits),
        "pilot_clips": len(clips),
        "adopted_events": labels_count,
        "verified_review_sessions": len(sessions),
        "overlay_frames_with_exact_pts_and_duration": frames_count,
        "manifest_sha256": MANIFEST_SHA256,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--ball-store", type=Path, required=True)
    parser.add_argument("--pilot-output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            verify(args.source_root, args.ball_store, args.pilot_output), sort_keys=True
        )
    )
