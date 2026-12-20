from __future__ import annotations

from dataclasses import replace

import pytest

from src.tennis_scene.evaluation.annotation_acceptance import (
    clip000_acceptance,
    summarize_reference,
)
from tests.support.ball3d_evaluation import make_annotations, make_inputs


@pytest.mark.parametrize(
    ("unavailable", "unknown", "unprocessed", "status"),
    [
        (81, 25, 0, "passed"),
        (82, 25, 0, "failed"),
        (81, 26, 0, "failed"),
        (81, 25, 1, "failed"),
    ],
)
def test_clip000_thresholds_apply_to_all_cameras_together(
    unavailable, unknown, unprocessed, status
):
    report = {
        "scope": {c: [0, 1010] for c in ("cam0", "cam1", "cam2")},
        "totals": {
            "total": 3030,
            "position_unavailable": unavailable,
            "final_unknown": unknown,
            "unprocessed": unprocessed,
        },
    }
    assert clip000_acceptance(report)["status"] == status


def test_reference_counts_final_kind_instead_of_precompletion_source_unknown():
    import numpy as np

    inputs = make_inputs(frames=4)
    uv = np.full((3, 4, 2), 10.0)
    kinds = np.array([["observed", "estimated", "unknown", "occluded"]] * 3)
    reference = make_annotations(inputs, uv, kinds).reference
    # Accepted estimated coordinates retain the original source_status=unknown.
    positions = {
        k: replace(r, source_status="unknown") if r.reference_kind == "estimated" else r
        for k, r in reference.positions.items()
    }
    report = summarize_reference(replace(reference, positions=positions))
    assert report["totals"] == {
        "total": 12,
        "position_usable": 6,
        "position_unavailable": 6,
        "final_unknown": 3,
        "unprocessed": 0,
    }
