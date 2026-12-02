"""One-to-one detector scoring and contact diagnostics on native frame indices."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast, get_args

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from src.tasks.ball_refiner_3d.events import EVENT_CLASSES
from src.tasks.ball_refiner_3d.post_training.labels import (
    MATCH_TOLERANCE,
    Annotations,
    Event,
)
from src.tasks.ball_refiner_3d.post_training.scoring import score_clip
from src.tasks.event_vlm.schema import (
    DIAGNOSTIC_TOLERANCE,
    ExcludedContact,
    GroundTruth,
    IgnoredReason,
    Outcome,
    ScoreClipOutcome,
)


@dataclass(frozen=True, slots=True)
class PeakMatch:
    frame: int
    kind: str
    score: float
    score_clip_outcome: ScoreClipOutcome
    outcome: Outcome = "fp"
    label: GroundTruth | None = None
    ignored_reason: IgnoredReason | None = None
    excluded_event_id: str | None = None
    nearby_gt_event_ids: tuple[str, ...] = ()
    nearby_excluded_contacts: tuple[ExcludedContact, ...] = ()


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


def match_clip(
    probability: NDArray[np.float32],
    labels: Sequence[GroundTruth],
    coverage: NDArray[np.bool_],
    excluded: Sequence[Mapping[str, Any]],
    *,
    fps: float,
) -> tuple[list[PeakMatch], tuple[GroundTruth, ...]]:
    """Record the original score first, then diagnose eligible unmatched peaks."""
    labels = tuple(sorted(labels, key=lambda e: (e.original_frame, e.event_id)))
    by_key = {(event.kind, event.original_frame): event for event in labels}
    annotations = Annotations(
        tuple(
            Event(
                e.original_frame,
                e.kind,
                e.annotation_status,
                e.old_in_point is not False,
                e.subtype,
            )
            for e in labels
            if e.kind in EVENT_CLASSES
        ),
        coverage,
        tuple(e.original_frame for e in labels if e.kind == "unknown"),
    )
    excluded_contacts = tuple(
        ExcludedContact(
            event_id=e["id"], original_frame=e["frame"], old_kind=e["old_kind"]
        )
        for e in excluded
    )
    matches: list[PeakMatch] = []
    missed: list[GroundTruth] = []
    matched_by_kind: dict[str, list[GroundTruth]] = defaultdict(list)
    for decision in score_clip(probability, annotations, fps):
        label = (
            None
            if decision.label is None
            else by_key[decision.kind, decision.label["frame"]]
        )
        frame = decision.prediction_frame
        if frame is None:
            if decision.outcome == "fn" and label is not None:
                missed.append(label)
            continue
        if decision.probability is None or decision.outcome not in get_args(
            ScoreClipOutcome
        ):
            raise ValueError(f"Unexpected score_clip prediction outcome: {decision}")
        baseline = cast(ScoreClipOutcome, decision.outcome)
        nearby = tuple(
            sorted(
                (
                    e
                    for e in excluded_contacts
                    if abs(e.original_frame - frame) <= MATCH_TOLERANCE
                ),
                key=lambda e: (
                    abs(e.original_frame - frame),
                    e.original_frame,
                    e.event_id,
                ),
            )
        )
        peak = PeakMatch(
            frame,
            decision.kind,
            decision.probability,
            baseline,
            label=label,
            nearby_gt_event_ids=tuple(
                e.event_id
                for e in labels
                if abs(e.original_frame - frame) <= MATCH_TOLERANCE
            ),
            nearby_excluded_contacts=nearby,
        )
        if baseline == "tp":
            assert label is not None
            matched_by_kind[decision.kind].append(label)
            peak = replace(peak, outcome="tp")
        elif baseline in ("outside_coverage", "near_uncertain"):
            peak = replace(peak, outcome="unscored", ignored_reason=baseline)
        matches.append(peak)

    for i, peak in enumerate(matches):
        if peak.outcome != "fp":
            continue
        duplicate = min(
            (
                e
                for e in matched_by_kind[peak.kind]
                if abs(e.original_frame - peak.frame) <= MATCH_TOLERANCE
            ),
            key=lambda e: (abs(e.original_frame - peak.frame), e.original_frame),
            default=None,
        )
        if duplicate is not None:
            matches[i] = replace(peak, outcome="duplicate", label=duplicate)

    missed.sort(key=lambda e: (e.original_frame, e.event_id))
    used_by_wrong_kind = _diagnose(matches, missed, "misclassified")
    _diagnose(
        matches,
        [e for e in missed if e.event_id not in used_by_wrong_kind],
        "timing_shift",
    )
    for i, peak in enumerate(matches):
        if peak.outcome != "fp":
            continue
        contact = next(
            (e for e in peak.nearby_excluded_contacts if e.old_kind == peak.kind), None
        )
        if contact is not None:
            matches[i] = replace(
                peak,
                outcome="unscored",
                ignored_reason="excluded_v4_contact",
                excluded_event_id=contact.event_id,
            )
    return sorted(matches, key=lambda peak: (peak.frame, peak.kind)), tuple(missed)
