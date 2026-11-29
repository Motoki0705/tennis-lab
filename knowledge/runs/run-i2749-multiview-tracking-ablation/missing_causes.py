"""Attribute T0 missing timestamps using original-row labels and fixed clip IDs."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from benchmark import input_options, inputs_from_args, read_json, write_json
from evaluate import UNKNOWN, TrialFrame, _predictions, load_labels, score

from src.tennis_scene.multiview_tracking.schema import PoseTracks

_CAUSES = (
    "no_valid_candidate",
    "duplicate_skeleton",
    "intra_track_id_mix",
    "selection_excluded",
    "temporal_disconnect",
    "unresolved",
)


def classify(
    frame: TrialFrame,
    tracks: PoseTracks,
    mapping: dict[int, str],
    candidate_tracks: dict[int, int],
    verified_track_ids: dict[str, set[int]],
) -> dict[str, str]:
    assigned = _predictions(tracks, frame)
    covered = {
        person
        for person in frame.present
        if any(mapping.get(p.track_id) == person == p.person for p in assigned)
    }
    duplicate = Counter(p.person for p in assigned if p.person in frame.present)
    by_slot = {p.track_id: p for p in assigned}
    slots = {label: slot for slot, label in mapping.items()}
    options: defaultdict[str, list[int]] = defaultdict(list)
    for i, name in frame.candidate_labels.items():
        options[name].append(i)
    result = {}
    for person in frame.present:
        if person in covered:
            continue
        slot = slots.get(person)
        current = by_slot.get(slot) if slot is not None else None
        rows = options[person]
        if person not in frame.confirmed_presence:
            cause = "unresolved"
        elif not rows:
            if any(
                person in frame.possible_people.get(index, ())
                for index in options[UNKNOWN]
            ):
                cause = "unresolved"
            else:
                cause = "no_valid_candidate"
        elif current is not None and current.person == UNKNOWN:
            cause = "unresolved"
        elif current is not None and duplicate[current.person] > 1:
            cause = "duplicate_skeleton"
        elif any(
            prediction.person in frame.present
            and prediction.person != person
            and prediction.track_id in verified_track_ids.get(person, ())
            for prediction in assigned
        ):
            # A single clip-wide mapping can favour the identity in a longer
            # segment. Preserve directly observed identity mixtures elsewhere
            # in the same selected track as evidence of the original failure.
            cause = "intra_track_id_mix"
        elif slot is not None:
            cause = "temporal_disconnect"
        else:
            # A complete alternative track without a selected slot is evidence of
            # exclusion; a pile of short fragments alone does not establish it.
            admissible = [
                tracks.selection.decisions[candidate_tracks[index]] for index in rows
            ]
            if any(
                d.court_frames >= tracks.selection.minimum_residence_frames and d.side
                for d in admissible
            ):
                cause = "selection_excluded"
            else:
                cause = "temporal_disconnect"
        result[person] = cause
    return result


def report_clip(
    tracks: PoseTracks,
    players: tuple[str, ...],
    gt: list[TrialFrame],
    target: list[int],
    *,
    mapping: dict[int, str] | None = None,
) -> dict[str, Any]:
    if mapping is None:
        mapping = score(players, gt, tracks)["id_map"]
    lookup = dict(
        zip(
            tracks.candidate_indices[tracks.observed].tolist(),
            tracks.track_ids[tracks.observed].tolist(),
            strict=True,
        )
    )
    available = {item.frame: item for item in gt}
    identities: defaultdict[str, set[int]] = defaultdict(set)
    for sample in gt:
        for prediction in _predictions(tracks, sample):
            if prediction.person in sample.present:
                identities[prediction.person].add(prediction.track_id)
    primary: Counter[str] = Counter()
    persons: Counter[str] = Counter()
    by_frame = []
    for frame in target:
        if frame not in available:
            primary["unreviewed"] += 1
            continue
        cause_by_player = classify(
            available[frame], tracks, mapping, lookup, identities
        )
        # Multiple players may be missing at the same timestamp. Attribute a
        # verified frame to the earliest demonstrated stage in the pipeline.
        possible = set(cause_by_player.values())
        first = next((cause for cause in _CAUSES if cause in possible), "unresolved")
        primary[first] += 1
        persons.update(cause_by_player.values())
        by_frame.append([frame, first, cause_by_player])
    return {
        "frames": len(target),
        "primary": primary,
        "people": persons,
        "frame_evidence": by_frame,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    input_options(parser)
    parser.add_argument("--ground-truth", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--anchor-labels", action="append", type=Path, default=[])
    parser.add_argument("--review", type=Path, required=True)
    args = parser.parse_args()
    anchors = {read_json(p)["clip_id"]: p for p in args.anchor_labels}
    if len(anchors) != len(args.anchor_labels):
        raise ValueError("Matching anchors must be supplied per clip")
    baseline = read_json(args.baseline)["clips"]
    names = tuple(name for name, data in baseline.items() if data["missing_frames"])
    all_counts: Counter[str] = Counter()
    results = {}
    for clip in inputs_from_args(args).clips(names=names, verify_media=False):
        target = baseline[clip.name]["missing_frames"]
        label_path = args.ground_truth / f"{clip.name}.json"
        result: dict[str, Any]
        if not label_path.is_file():
            result = {
                "frames": len(target),
                "primary": {"unreviewed": len(target)},
                "people": {},
                "frame_evidence": [],
            }
        else:
            candidates = clip.candidates()
            players, frames = load_labels(
                label_path,
                candidates,
                clip.source.clip_id,
                clip.pins["candidates"]["sha256"],
            )
            anchor = anchors.get(clip.source.clip_id)
            if anchor is not None:
                identities, extra = load_labels(
                    anchor,
                    candidates,
                    clip.source.clip_id,
                    clip.pins["candidates"]["sha256"],
                    review_root=args.review / clip.name,
                )
                if identities != players or {f.frame for f in extra} & {
                    f.frame for f in frames
                }:
                    raise ValueError(
                        "Matching anchors must add independently labelled frames to this clip"
                    )
                frames = sorted([*frames, *extra], key=lambda f: f.frame)
            result = report_clip(clip.archived_tracks(), players, frames, target)
        all_counts.update(result["primary"])
        results[clip.name] = result
    write_json(
        args.output / "missing_causes.json",
        {"totals": all_counts, "frames": sum(all_counts.values()), "clips": results},
    )
    print(dict(all_counts))


if __name__ == "__main__":
    main()
