"""Verify visual review decisions on original detector rows and build candidate GT."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from benchmark import (
    Clip,
    file_sha256,
    input_options,
    inputs_from_args,
    read_json,
    require_sha256,
    write_json,
)
from evaluate import ABSENT, BACKGROUND, UNKNOWN, candidate_label
from numpy.typing import NDArray

from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonPoseFeaturesOutput,
)

PLAYERS = ("A", "B", "C", "D")
TORSO = np.asarray((5, 6, 11, 12), dtype=np.int64)


def same_frame_matches(
    row: int,
    known_rows: list[int],
    detections: PersonDetectionOutput,
    pose: PersonPoseFeaturesOutput,
) -> list[int]:
    """Only transfer a reviewed label to tightly coincident 2D duplicate rows."""
    if not known_rows:
        return []
    boxes = detections.boxes_xyxy
    left = boxes[row]
    right = boxes[known_rows]
    span = left[2:] - left[:2]
    height = float(span[1])
    if min(span) <= 0:
        return []
    overlap = np.maximum(
        0, np.minimum(left[2:], right[:, 2:]) - np.maximum(left[:2], right[:, :2])
    ).prod(axis=1)
    union = (
        np.prod(span)
        + np.maximum(0, right[:, 2:] - right[:, :2]).prod(axis=1)
        - overlap
    )
    src = pose.keypoints[row, TORSO]
    dst = pose.keypoints[known_rows][:, TORSO]
    present = (src[:, 2] >= 0.4) & (dst[:, :, 2] >= 0.4)
    residual = np.linalg.norm(src[:, :2] - dst[:, :, :2], axis=2) / height
    support = present.sum(axis=1)
    close = (
        (overlap >= 0.70 * union)
        & (support >= 3)
        & ((present * residual).sum(axis=1) <= 0.045 * support)
        & (np.where(present, residual, 0).max(axis=1) <= 0.08)
    )
    return [known_rows[int(i)] for i in np.flatnonzero(close)]


def camera_labels(
    camera: str,
    member: dict[str, Any],
    atlas: dict[str, Any],
    review: dict[str, Any],
) -> tuple[dict[int, str], dict[int, int], int]:
    labels: dict[int, str] = {}
    units: dict[int, int] = {}
    samples = 0
    frames = member["row_frames"]
    reviewed: set[str] = set()
    for label, reviewed_groups in review[camera].items():
        if label not in (*PLAYERS, BACKGROUND):
            raise ValueError(f"Invalid visual label on {camera}: {label}")
        for unit in reviewed_groups:
            key = str(unit)
            if key in reviewed:
                raise ValueError(f"{camera} unit {key} was annotated twice")
            reviewed.add(key)
            refs = atlas[camera][key]
            rows = member["unit_members"][key]
            anchors = refs["sample_rows"]
            if not set(anchors) <= set(rows):
                raise ValueError(f"{camera} has changed original rows in unit {key}")
            start, stop = frames[anchors[0]], frames[anchors[-1]]
            samples += len(anchors)
            for row in rows:
                if start <= frames[row] <= stop:
                    if row in labels:
                        raise ValueError(f"{camera} has duplicate source row {row}")
                    labels[row] = label
                    units[row] = unit
    return labels, units, samples


def compile_clip(
    clip: Clip,
    packet: Path,
    atlas_root: Path,
    review: dict[str, Any],
    output: Path,
) -> dict[str, Any]:
    units = read_json(packet)
    atlas_file = atlas_root / "atlas.json"
    atlas = read_json(atlas_file)
    pinned = clip.pins["candidates"]
    if any(
        d["clip_id"] != clip.source.clip_id or d["candidate_pin"] != pinned
        for d in (units, atlas)
    ):
        raise ValueError(
            "Packet and visual atlas do not pin the same 3D candidate artifact"
        )
    require_sha256(atlas_file, review["atlas_sha256"])
    for name, digest in review["visual_evidence"].items():
        require_sha256(atlas_root / name, digest)
    for cam, mapping in review["labels"].items():
        for values in mapping.values():
            for unit in values:
                page = atlas["units"][cam][str(unit)]["sheet"]
                if page not in review["visual_evidence"]:
                    raise ValueError(f"Missing visual evidence for {cam} unit {unit}")
    if not review.get("roster") or set(review["roster"]) != set(PLAYERS):
        raise ValueError("Each clip requires a visually identified playing roster")

    candidates = clip.candidates()
    observations = clip.observations(candidates)
    verified = []
    review_units = 0
    review_samples = 0
    for cam, (det, _) in zip(clip.source.camera_ids, observations, strict=True):
        member = units["cameras"][cam]
        axis: NDArray[np.int64] = np.repeat(
            np.arange(clip.source.num_frames), np.diff(det.frame_offsets)
        )
        if not np.array_equal(axis, np.asarray(member["row_frames"])):
            raise ValueError(f"{clip.name}/{cam}: unit row/frame relation changed")
        labels, membership, samples = camera_labels(
            cam, member, atlas["units"], review["labels"]
        )
        verified.append((labels, membership))
        review_samples += samples
        review_units += len(set(membership.values()))

    summary: Counter[str] = Counter()
    result = []
    for frame in units["target_frames"]:
        list_ids = []
        direct_presence: set[str] = set()
        for (det, _), (labels, _) in zip(observations, verified, strict=True):
            first, last = det.frame_offsets[frame : frame + 2]
            checked = [i for i in range(first, last) if i in labels]
            list_ids.append(checked)
            direct_presence.update(
                labels[row] for row in checked if labels[row] in PLAYERS
            )

        first, last = candidates.frame_offsets[frame : frame + 2]
        assembled = []
        uncertain_frame = False
        for candidate in range(first, last):
            support: list[tuple[int, str]] = []
            source_checks: list[tuple[str, int] | tuple[str] | None] = []
            for v, signed in enumerate(candidates.source_rows[candidate]):
                row = int(signed)
                if row < 0:
                    support.append((-1, ABSENT))
                    source_checks.append(None)
                    continue
                labels, memberships = verified[v]
                label = labels.get(row)
                method: tuple[str, int] | tuple[str]
                if label is not None:
                    method = ("visual_unit", memberships[row])
                else:
                    refs = same_frame_matches(row, list_ids[v], *observations[v])
                    options = {labels[original] for original in refs}
                    if len(options) == 1:
                        label = next(iter(options))
                        method = ("same_frame_pose_duplicate", min(refs))
                    else:
                        label = UNKNOWN
                        method = ("unresolved",)
                summary[method[0]] += 1
                support.append((row, label))
                source_checks.append(method)
            label = candidate_label([entry[1] for entry in support], set(PLAYERS))
            uncertain_frame |= label == UNKNOWN
            summary[f"candidate_{label}"] += 1
            assembled.append(
                {
                    "candidate_index": candidate,
                    "support": support,
                    "checks": source_checks,
                }
            )
        summary["frames"] += 1
        summary["all_four_2d_present"] += len(direct_presence) == 4
        summary["frames_with_unknown_candidate"] += uncertain_frame
        result.append(
            {
                "frame": frame,
                "present": PLAYERS,
                "confirmed_2d_presence": sorted(direct_presence),
                "candidates": assembled,
            }
        )

    counts = {**summary, "review_units": review_units, "review_samples": review_samples}
    doc = {
        "version": 1,
        "clip_id": clip.source.clip_id,
        "candidate_sha256": pinned["sha256"],
        "camera_ids": clip.source.camera_ids,
        "players": PLAYERS,
        "frames": result,
        "scope": "playing-roster presence with visual 2D confirmation recorded per frame",
        "annotation_source": {
            "atlas_sha256": file_sha256(atlas_file),
            "packet_sha256": file_sha256(packet),
            "visual_evidence": review["visual_evidence"],
            "roster": review["roster"],
        },
        "summary": counts,
    }
    write_json(output / f"{clip.name}.json", doc)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    input_options(parser)
    parser.add_argument("--packets", required=True, type=Path)
    parser.add_argument("--atlases", required=True, type=Path)
    parser.add_argument("--visual-reviews", required=True, type=Path)
    args = parser.parse_args()
    review_entries = read_json(args.visual_reviews)
    if review_entries.get("version") != 1:
        raise ValueError("Unsupported visual review format")
    reviews = review_entries["clips"]
    summary = {}
    for clip in inputs_from_args(args).clips(names=tuple(reviews)):
        summary[clip.name] = compile_clip(
            clip,
            args.packets / clip.name / "units.json",
            args.atlases / clip.name,
            reviews[clip.name],
            args.output,
        )
        print(clip.name, summary[clip.name], flush=True)
    write_json(args.output / "summary.json", {"clips": summary})


if __name__ == "__main__":
    main()
