"""Evaluate measured slot assignments against independently labelled source observations."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from benchmark import (
    file_sha256,
    input_options,
    inputs_from_args,
    read_json,
    require_sha256,
    write_json,
)
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from src.tennis_scene.multiview_pose.schema import FramePoseCandidates
from src.tennis_scene.multiview_tracking.schema import PoseTracks
from src.tennis_scene.multiview_tracking.storage import read_tracks

ABSENT = "-"
BACKGROUND = "background"
UNKNOWN = "unknown"
MIXED = "mixed"


@dataclass(frozen=True)
class TrialFrame:
    frame: int
    present: tuple[str, ...]
    candidate_labels: dict[int, str]
    possible_people: dict[int, frozenset[str]]
    confirmed_presence: frozenset[str]


def candidate_label(labels: list[str], allowed: set[str]) -> str:
    known = set(labels) - {UNKNOWN, ABSENT}
    if len(known) > 1:
        return MIXED
    if UNKNOWN in labels or not known:
        return UNKNOWN
    label = next(iter(known))
    return label if label in allowed else BACKGROUND


def load_labels(
    path: Path,
    candidates: FramePoseCandidates,
    clip_id: str,
    candidate_sha: str,
    *,
    review_root: Path | None = None,
) -> tuple[tuple[str, ...], list[TrialFrame]]:
    document = read_json(path)
    if (
        document.get("version"),
        document.get("clip_id"),
        document.get("candidate_sha256"),
    ) != (1, clip_id, candidate_sha):
        raise ValueError("Candidate GT version or input pin mismatch")
    names = tuple(document["players"])
    expected = set(names)
    if (
        len(names) != 4
        or len(expected) != 4
        or expected & {ABSENT, BACKGROUND, UNKNOWN, MIXED}
    ):
        raise ValueError(
            "Ground truth requires four distinct anonymous clip-local players"
        )
    if document["camera_ids"] != list(candidates.camera_ids):
        raise ValueError("Candidate GT camera order mismatch")
    results = []
    previous = -1
    for record in document["frames"]:
        frame = record["frame"]
        if (
            type(frame) is not int
            or not previous < frame < len(candidates.frame_offsets) - 1
        ):
            raise ValueError(
                "Ground truth must be on a unique ascending original frame axis"
            )
        previous = frame
        present = tuple(record["present"])
        if not set(present) <= expected or len(set(present)) != len(present):
            raise ValueError("Invalid ground truth player presence")
        if review_root is not None:
            require_sha256(review_root / record["review_file"], record["review_sha256"])
        first, last = map(int, candidates.frame_offsets[frame : frame + 2])
        if len(record["candidates"]) != last - first:
            raise ValueError(
                "Ground truth must account for every candidate at a reviewed frame"
            )
        labels = {}
        possible = {}
        for position, item in enumerate(record["candidates"], start=first):
            emitted_rows = tuple(tuple(entry) for entry in item["support"])
            if item.get("candidate_index") != position or len(emitted_rows) != len(
                candidates.camera_ids
            ):
                raise ValueError("Candidate GT row order mismatch")
            if tuple(row for row, _ in emitted_rows) != tuple(
                candidates.source_rows[position]
            ):
                raise ValueError("Candidate GT references different original rows")
            values = [label for _, label in emitted_rows]
            for row, label in emitted_rows:
                if (row == -1) != (label == ABSENT) or label not in expected | {
                    ABSENT,
                    BACKGROUND,
                    UNKNOWN,
                }:
                    raise ValueError("Missing view or support label is inconsistent")
                if label in expected and label not in present:
                    raise ValueError(
                        "A support label is absent from the frame's adjudicated people"
                    )
            label = candidate_label(values, expected)
            labels[position] = label
            if label == UNKNOWN:
                named = set(values) - {UNKNOWN, ABSENT}
                possible[position] = frozenset(named & expected if named else present)
        confirmed = frozenset(record.get("confirmed_2d_presence", present))
        if not confirmed <= set(present):
            raise ValueError("Confirmed presence differs from the playing roster")
        results.append(TrialFrame(frame, present, labels, possible, confirmed))
    return names, results


@dataclass(frozen=True)
class Prediction:
    track_id: int
    candidate: int
    person: str
    ambiguous: bool


def _predictions(tracks: PoseTracks, frame: TrialFrame) -> list[Prediction]:
    # id_ambiguous also covers joins without a proven numerical margin.
    track_ids = set(tracks.selection.selected_track_ids)
    start, stop = tracks.frame_offsets[frame.frame : frame.frame + 2]
    return [
        Prediction(
            int(tracks.track_ids[row]),
            int(tracks.candidate_indices[row]),
            frame.candidate_labels[int(tracks.candidate_indices[row])],
            bool(tracks.id_ambiguous[row] or tracks.frame_ambiguous[row]),
        )
        for row in range(start, stop)
        if tracks.candidate_indices[row] >= 0 and tracks.track_ids[row] in track_ids
    ]


def _match(
    matrix: NDArray[np.floating] | NDArray[np.integer],
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    truth, pred = linear_sum_assignment(matrix, maximize=True)
    valid = matrix[truth, pred] > 0
    return truth[valid], pred[valid]


def score(
    players: tuple[str, ...], frames: list[TrialFrame], tracks: PoseTracks
) -> dict[str, Any]:
    """TrackEval-style counts with binary membership verified from each source row."""
    if not frames:
        raise ValueError("Evaluation requires at least one adjudicated frame")
    tracker_ids = tracks.selection.selected_track_ids
    person_index = {name: i for i, name in enumerate(players)}
    slot_index = {track_id: i for i, track_id in enumerate(tracker_ids)}
    predicted = [_predictions(tracks, f) for f in frames]
    num_ids, num_slots = len(players), len(tracker_ids)
    id_opportunities: NDArray[np.float64] = np.zeros((num_ids, num_slots), np.float64)
    hota_alignment = np.zeros_like(id_opportunities)
    gt_total: NDArray[np.int64] = np.zeros(num_ids, np.int64)
    pred_total: NDArray[np.int64] = np.zeros(num_slots, np.int64)
    for gt, rows in zip(frames, predicted, strict=True):
        for name in gt.present:
            gt_total[person_index[name]] += 1
        multiplicity = Counter(row.person for row in rows)
        for row in rows:
            pred_col = slot_index[row.track_id]
            pred_total[pred_col] += 1
            if row.person in person_index:
                index = person_index[row.person]
                id_opportunities[index, pred_col] += 1
                hota_alignment[index, pred_col] += 1 / multiplicity[row.person]
    costs = gt_total[:, None] + pred_total - hota_alignment
    alignment = np.divide(
        hota_alignment, costs, out=np.zeros_like(costs, dtype=float), where=costs > 0
    )
    gt_rows, pred_cols = _match(id_opportunities)
    matcher = {
        tracker_ids[j]: players[i] for i, j in zip(gt_rows, pred_cols, strict=True)
    }
    idtp = int(id_opportunities[gt_rows, pred_cols].sum())
    hota_counts = np.zeros_like(id_opportunities)
    continuity_counts: Counter[str] = Counter()
    last_track: dict[str, int] = {}
    missing: set[str] = set()
    frame_totals: Counter[str] = Counter()
    rates: dict[str, Counter[str]] = {"all": Counter(), "unambiguous": Counter()}
    previous_frame = -2
    confirmed_correct_frames = []
    gap_lengths: dict[str, int] = dict.fromkeys(players, 0)
    finished_gaps = []
    for gt, rows in zip(frames, predicted, strict=True):
        if gt.frame != previous_frame + 1:
            last_track.clear()
            missing.clear()
            gap_lengths = dict.fromkeys(players, 0)
        previous_frame = gt.frame
        counts = Counter(row.person for row in rows if row.person in person_index)
        present = {name for name in gt.present}
        frame_totals["frames"] += 1
        frame_totals["gt_four"] += len(present) == 4
        frame_totals["gt_four_confirmed_in_2d"] += len(gt.confirmed_presence) == 4
        frame_totals["candidate_complete_four"] += (
            len(set(gt.candidate_labels.values()) & present) == 4
        )
        frame_totals["four_slots_present"] += len(rows) == 4
        frame_totals["duplicate_player_frame"] += any(n > 1 for n in counts.values())
        frame_totals["unknown_predicted"] += sum(row.person == UNKNOWN for row in rows)
        frame_totals["background_predicted"] += sum(
            row.person == BACKGROUND for row in rows
        )
        frame_totals["mixed_predicted"] += sum(row.person == MIXED for row in rows)
        matched_set = {
            row.person for row in rows if matcher.get(row.track_id) == row.person
        }
        frame_totals["correct_four"] += len(matched_set) == 4
        if len(matched_set) == 4:
            confirmed_correct_frames.append(gt.frame)
        frame_totals["possibly_correct_four"] += len(rows) == 4 and all(
            matcher.get(row.track_id) == row.person
            or matcher.get(row.track_id) in gt.possible_people.get(row.candidate, ())
            for row in rows
        )
        for key, subset in (
            ("all", rows),
            ("unambiguous", [row for row in rows if not row.ambiguous]),
        ):
            rates[key]["retained"] += len(subset)
            rates[key]["correct"] += sum(
                matcher.get(row.track_id) == row.person for row in subset
            )
        for name in present:
            if name in matched_set:
                if gap_lengths[name]:
                    finished_gaps.append(gap_lengths[name])
                    gap_lengths[name] = 0
            else:
                gap_lengths[name] += 1

        # A single geometry-free similarity definition applies to all alpha
        # because the independently adjudicated match indicator is 0 or 1.
        gt_indexes = [person_index[name] for name in gt.present]
        pred_indexes = [slot_index[row.track_id] for row in rows]
        legal = np.asarray(
            [[name == row.person for row in rows] for name in gt.present], dtype=bool
        ).reshape(len(gt_indexes), len(pred_indexes))
        a, b = _match(legal * alignment[np.ix_(gt_indexes, pred_indexes)])
        for x, y in zip(a, b, strict=True):
            hota_counts[gt_indexes[x], pred_indexes[y]] += 1
        # CLEAR associates a previous-frame match first when available; IDSW
        # counts a change of the last observed tracker ID after a true gap too.
        persist = np.asarray(
            [
                [
                    last_track.get(name) == row.track_id and name not in missing
                    for row in rows
                ]
                for name in gt.present
            ],
            dtype=np.float64,
        ).reshape(legal.shape)
        paired_a, paired_b = _match(legal * (1 + 1000 * persist))
        reached = set()
        for x, y in zip(paired_a, paired_b, strict=True):
            name, new_track = gt.present[x], rows[y].track_id
            reached.add(name)
            if name in last_track and last_track[name] != new_track:
                continuity_counts["id_switches"] += 1
            if name in missing:
                continuity_counts["fragments"] += 1
                missing.remove(name)
            last_track[name] = new_track
        missing.update((present & last_track.keys()) - reached)

    finished_gaps.extend(n for n in gap_lengths.values() if n)
    tp = int(hota_counts.sum())
    fp, fn = int(pred_total.sum()) - tp, int(gt_total.sum()) - tp
    union = gt_total[:, None] + pred_total - hota_counts
    association = np.divide(
        hota_counts, union, out=np.zeros_like(hota_counts), where=union > 0
    )
    ass_sum = float(np.sum(hota_counts * association))
    det_a = tp / max(1, tp + fp + fn)
    ass_a = ass_sum / tp if tp else 0
    correct, seen = rates["all"]["correct"], rates["all"]["retained"]
    actual = int(gt_total.sum())
    continuous = len(frames) == tracks.frame_offsets.size - 1
    return {
        "frames": dict(frame_totals),
        "confirmed_correct_frames": confirmed_correct_frames,
        "id_map": matcher,
        "idf1": 2 * idtp / max(1, seen + actual),
        "idtp": idtp,
        "idfp": seen - idtp,
        "idfn": actual - idtp,
        "hota": float(np.sqrt(det_a * ass_a)),
        "ass_a": ass_a,
        "det_a": det_a,
        "hota_tp": tp,
        "hota_fp": fp,
        "hota_fn": fn,
        "hota_association_sum": ass_sum,
        "correct_four_coverage": frame_totals["correct_four"]
        / max(1, frame_totals["gt_four"]),
        "possible_four_coverage": frame_totals["possibly_correct_four"]
        / max(1, frame_totals["gt_four"]),
        "candidate_conditioned_correct_four_coverage": frame_totals["correct_four"]
        / max(1, frame_totals["candidate_complete_four"]),
        "wrong_player_rate": (seen - correct - frame_totals["unknown_predicted"])
        / max(1, seen),
        "annotation_unknown_rate": frame_totals["unknown_predicted"] / max(1, seen),
        "abstain_rate": max(0, actual - seen) / max(1, actual),
        "duplicate_person_in_two_slots_rate": frame_totals["duplicate_player_frame"]
        / len(frames),
        "id_switches": continuity_counts["id_switches"] if continuous else None,
        "fragments": continuity_counts["fragments"] if continuous else None,
        "p95_missing_run_frames": float(np.quantile(finished_gaps, 0.95))
        if continuous and finished_gaps
        else None,
        "max_missing_run_frames": max(finished_gaps)
        if continuous and finished_gaps
        else None,
        "precision_coverage": {
            label: {
                "count": values["retained"],
                "correct": values["correct"],
                "coverage": values["retained"] / max(1, actual),
                "precision": values["correct"] / max(1, values["retained"]),
            }
            for label, values in rates.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    input_options(parser)
    parser.add_argument("--label-file", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    document = read_json(args.label_file)
    (clip,) = inputs_from_args(args).clips(
        names=(document["clip_id"].rsplit("/", 1)[1],)
    )
    candidates = clip.candidates()
    players, frames = load_labels(
        args.label_file,
        candidates,
        clip.source.clip_id,
        clip.pins["candidates"]["sha256"],
        review_root=args.review,
    )
    result = {}
    for variant, record in read_json(args.replay / "replay.json")[clip.name].items():
        tracks = read_tracks(
            args.replay / variant / clip.source.clip_id,
            expected_artifact_id=record["tracks"]["artifact_id"],
        )
        result[variant] = score(players, frames, tracks)
        print(
            clip.name,
            variant,
            result[variant]["correct_four_coverage"],
            result[variant]["idf1"],
            flush=True,
        )
    write_json(
        args.output / "scores.json",
        {
            "gt_sha256": file_sha256(args.label_file),
            "clip_id": clip.source.clip_id,
            "variants": result,
        },
    )


if __name__ == "__main__":
    main()
