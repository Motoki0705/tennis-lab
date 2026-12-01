"""One-to-one detector scoring and contact diagnostics on native frame indices."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from src.tasks.ball_refiner_3d.events import EVENT_CLASSES
from src.tasks.ball_refiner_3d.inference.segmentation import pick_class_event_frames
from src.tasks.ball_refiner_3d.post_training.labels import MATCH_TOLERANCE, Annotations
from src.tasks.event_vlm.schema import (
    DIAGNOSTIC_TOLERANCE,
    GroundTruth,
    IgnoredReason,
    Outcome,
)
from src.utils.physics.ball.events import match_event_pairs


@dataclass(frozen=True, slots=True)
class PeakMatch:
    frame: int
    kind: str
    score: float
    outcome: Outcome = "fp"
    label: GroundTruth | None = None
    ignored_reason: IgnoredReason | None = None
    excluded_event_id: str | None = None


def _diagnose(
    matches: list[PeakMatch],
    missed: Sequence[GroundTruth],
    outcome: Outcome,
) -> set[str]:
    pending = [index for index, peak in enumerate(matches) if peak.outcome == "fp"]
    if not pending or not missed:
        return set()
    distance = np.abs(
        np.array([matches[i].frame for i in pending])[:, None]
        - np.array([event.original_frame for event in missed])[None, :]
    )
    same_kind = np.equal(
        np.array([matches[i].kind for i in pending])[:, None],
        np.array([event.kind for event in missed])[None, :],
    )
    if outcome == "misclassified":
        valid = ~same_kind & (distance <= MATCH_TOLERANCE)
    else:
        valid = (
            same_kind
            & (distance > MATCH_TOLERANCE)
            & (distance <= DIAGNOSTIC_TOLERANCE)
        )
    # A diagnostic pass may reference an FN once, just like the primary 1:1 pass.
    penalty = min(len(pending), len(missed)) * DIAGNOSTIC_TOLERANCE + 1
    rows, columns = linear_sum_assignment(np.where(valid, distance, penalty))
    used = set()
    for row, column in zip(rows, columns, strict=True):
        if valid[row, column]:
            index, event = pending[row], missed[column]
            matches[index] = replace(matches[index], outcome=outcome, label=event)
            used.add(event.event_id)
    return used


def _unscored(
    frame: int,
    channel: int,
    coverage: NDArray[np.bool_],
    uncertain: NDArray[np.bool_],
    excluded: Sequence[Mapping[str, Any]],
) -> tuple[IgnoredReason | None, str | None]:
    near = min(
        (e for e in excluded if abs(e["frame"] - frame) <= MATCH_TOLERANCE),
        key=lambda e: (abs(e["frame"] - frame), e["frame"], e["id"]),
        default=None,
    )
    if near is not None:
        return "excluded_v4_contact", near["id"]
    if not coverage[frame]:
        return "outside_coverage", None
    if uncertain[frame, channel]:
        return "near_uncertain", None
    return None, None


def match_clip(
    probability: NDArray[np.float32],
    labels: Sequence[GroundTruth],
    coverage: NDArray[np.bool_],
    excluded: Sequence[Mapping[str, Any]],
) -> tuple[list[PeakMatch], tuple[GroundTruth, ...]]:
    """Return one record per peak and a separate list of every unmatched positive."""
    if probability.shape != (len(coverage), len(EVENT_CLASSES)):
        raise ValueError("Scores and annotation coverage must use the same clip grid")
    # Use the existing uncertain and unknown-frame masks on the V4 vocabulary.
    uncertain = Annotations.from_document(
        {
            "frames": len(coverage),
            "unlabelable": [],
            "events": [
                {
                    "frame": e.original_frame,
                    "kind": e.kind,
                    "status": e.annotation_status,
                }
                for e in labels
            ],
        }
    ).ignored_near_uncertain()
    labels = tuple(sorted(labels, key=lambda e: (e.original_frame, e.event_id)))
    positives = tuple(
        e
        for e in labels
        if e.annotation_status != "uncertain" and e.kind in EVENT_CLASSES
    )
    matches = []
    found: set[str] = set()
    peaks = pick_class_event_frames(probability)
    for channel, (kind, proposed) in enumerate(peaks.items()):
        by_frame = {e.original_frame: e for e in positives if e.kind == kind}
        pairs = match_event_pairs(
            proposed, np.asarray(list(by_frame), dtype=np.int64), MATCH_TOLERANCE
        )
        by_peak = {int(peak): by_frame[int(frame)] for peak, frame in pairs}
        used = tuple(by_peak.values())
        found.update(label.event_id for label in used)
        for value in proposed:
            frame = int(value)
            peak = PeakMatch(frame, kind, float(probability[frame, channel]))
            if frame in by_peak:
                matches.append(replace(peak, outcome="tp", label=by_peak[frame]))
                continue
            reason, excluded_id = _unscored(
                frame, channel, coverage, uncertain, excluded
            )
            if reason is not None:
                matches.append(
                    replace(
                        peak,
                        outcome="unscored",
                        ignored_reason=reason,
                        excluded_event_id=excluded_id,
                    )
                )
                continue
            duplicate = min(
                (e for e in used if abs(e.original_frame - frame) <= MATCH_TOLERANCE),
                key=lambda e: (abs(e.original_frame - frame), e.original_frame),
                default=None,
            )
            matches.append(
                peak
                if duplicate is None
                else replace(peak, outcome="duplicate", label=duplicate)
            )
    missed = tuple(label for label in positives if label.event_id not in found)
    used_by_wrong_kind = _diagnose(matches, missed, "misclassified")
    _diagnose(
        matches,
        [e for e in missed if e.event_id not in used_by_wrong_kind],
        "timing_shift",
    )
    return sorted(matches, key=lambda peak: (peak.frame, peak.kind)), missed
