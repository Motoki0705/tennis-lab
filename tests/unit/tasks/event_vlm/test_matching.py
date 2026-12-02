import numpy as np
from numpy.typing import NDArray

from src.tasks.event_vlm.matching import match_clip
from src.tasks.event_vlm.schema import GroundTruth


def _label(frame: int, kind: str, subtype: str, status: str = "certain") -> GroundTruth:
    return GroundTruth(
        event_id=f"e{frame}",
        original_frame=frame,
        kind=kind,
        subtype=subtype,
        annotation_status=status,
    )


def test_class_specific_matching_is_one_to_one_and_leaves_diagnostic_fns() -> None:
    labels = (
        _label(10, "shot", "serve_overhead"),
        _label(14, "shot", "volley_forehand"),
        _label(20, "shot", "volley_backhand"),
        _label(30, "net", "service_let"),
        _label(39, "shot", "serve_underhand"),
        _label(75, "bounce", "bounce", "uncertain"),
        _label(80, "unknown", "unknown"),
    )
    probability: NDArray[np.float32] = np.zeros((90, 3), dtype=np.float32)
    probability[[8, 12, 19, 22, 35, 79], 0] = [0.8, 0.9, 0.6, 0.95, 0.8, 0.7]
    probability[[30, 76], 1] = 0.7
    probability[[51, 60, 71], 2] = 0.85
    coverage: NDArray[np.bool_] = np.ones(90, dtype=bool)
    coverage[[12, 71]] = False
    matches, false_negatives = match_clip(
        probability,
        labels,
        coverage,
        [
            {"id": "e30-outside", "frame": 30, "old_kind": "shot"},
            {"id": "e35-outside", "frame": 35, "old_kind": "bounce"},
            {"id": "e50", "frame": 50, "old_kind": "net"},
            {"id": "e60", "frame": 60, "old_kind": "bounce"},
            {"id": "e71", "frame": 71, "old_kind": "net"},
        ],
        fps=60,
    )
    assert [
        (
            r.frame,
            r.outcome,
            r.label.event_id if r.label else None,
            r.ignored_reason,
            r.excluded_event_id,
        )
        for r in matches
    ] == [
        (8, "tp", "e10", None, None),
        (12, "tp", "e14", None, None),
        (19, "tp", "e20", None, None),
        (22, "duplicate", "e20", None, None),
        (30, "misclassified", "e30", None, None),
        (35, "timing_shift", "e39", None, None),
        (51, "unscored", None, "excluded_v4_contact", "e50"),
        (60, "fp", None, None, None),
        (71, "unscored", None, "outside_coverage", None),
        (76, "unscored", None, "near_uncertain", None),
        (79, "unscored", None, "near_uncertain", None),
    ]
    assert [label.event_id for label in false_negatives] == ["e30", "e39"]
    by_frame = {peak.frame: peak for peak in matches}
    assert [
        by_frame[frame].score_clip_outcome for frame in (12, 30, 35, 51, 60, 71, 76)
    ] == [
        "tp",
        "fp",
        "fp",
        "fp",
        "fp",
        "outside_coverage",
        "near_uncertain",
    ]
    assert {
        frame: tuple(e.event_id for e in by_frame[frame].nearby_excluded_contacts)
        for frame in (30, 35, 51, 60, 71)
    } == {
        30: ("e30-outside",),
        35: ("e35-outside",),
        51: ("e50",),
        60: ("e60",),
        71: ("e71",),
    }
