from __future__ import annotations

from typing import Any

import pytest

from scripts.tennis_web.verify_match import (
    _compare_miss_numerators,
    _compare_shot_trajectory,
)


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("missing", "Saved trajectory is missing"),
        ("input_version", "Trajectory input or version differs"),
        ("samples", "Trajectory samples differ"),
    ],
)
def test_compare_shot_trajectory_rejects_missing_or_changed_evidence(
    defect: str,
    message: str,
) -> None:
    raw = {
        "trajectory_missing_reason": None,
        "trajectory_evidence": {
            "version": "shot_trajectory.v1",
            "source_kind": "observed",
            "segment_sample_counts": [2],
            "input": {
                "scene_schema_version": 5,
                "scene_sha256": "a" * 64,
                "geometry_version": "s4_geometry.v3",
                "observation_sha256": None,
            },
        },
    }
    trajectory: dict[str, Any] = {
        "coordinateSystem": "court_pair_a_negative_y",
        "version": "shot_trajectory.v1",
        "sourceKind": "observed",
        "input": {
            "sceneSchemaVersion": 5,
            "sceneSha256": "a" * 64,
            "geometryVersion": "s4_geometry.v3",
            "observationSha256": None,
        },
        "segments": [[[0.0, 1.5, -6.1, 1.5], [0.05, 2.0, -4.0, 1.6]]],
    }
    shot = {"id": "s-50", "trajectory": trajectory, "trajectoryMissingReason": None}
    _compare_shot_trajectory(shot, raw)

    if defect == "missing":
        shot.update(
            trajectory=None, trajectoryMissingReason="court_end_input_unregistered"
        )
    elif defect == "input_version":
        trajectory["input"]["sceneSchemaVersion"] = 4
    else:
        trajectory["segments"] = []
    with pytest.raises(ValueError, match=f"{message} for s-50"):
        _compare_shot_trajectory(shot, raw)


def test_compare_shot_trajectory_requires_the_saved_missing_reason() -> None:
    raw = {
        "trajectory_evidence": None,
        "trajectory_missing_reason": "contact_coordinates_missing",
    }
    shot = {
        "id": "s-30",
        "trajectory": None,
        "trajectoryMissingReason": "contact_coordinates_missing",
    }
    _compare_shot_trajectory(shot, raw)
    shot["trajectoryMissingReason"] = "court_end_input_unregistered"
    with pytest.raises(ValueError, match="Trajectory hold differs for s-30"):
        _compare_shot_trajectory(shot, raw)


def test_compare_miss_numerators_checks_the_result_exposed_for_the_shot_id() -> None:
    outcome: dict[str, str | None] = {
        "result": "out_long",
        "kind": "reference",
        "source": "geometry_line_call_candidate",
        "holdReason": None,
    }
    row = {"id": "s-50", "hitter": {"side": "B"}, "outcome": outcome}
    snapshot = {
        "id": 7,
        "metric_id": "shot.out_long_rate",
        "subject_type": "team",
        "subject_id": "B",
        "source_ids": {
            "denominator_ball_event_ids": [50],
            "numerator_ball_event_ids": [50],
        },
    }
    assert _compare_miss_numerators([row], [snapshot])["adopted_outcomes_by_kind"] == {
        "reference": 1
    }
    outcome["result"] = "out_wide"
    with pytest.raises(ValueError, match="decisions differ from miss numerator"):
        _compare_miss_numerators([row], [snapshot])
