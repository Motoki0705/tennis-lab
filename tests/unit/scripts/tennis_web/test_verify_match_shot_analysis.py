from __future__ import annotations

from typing import Any

import pytest

from scripts.tennis_web.verify_match import (
    _compare_miss_numerators,
    _compare_practical_miss_rates,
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
        "numerator": 1,
        "denominator": 1,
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


def test_own_court_bounce_counts_only_in_overall_miss_rate_for_both_readings() -> None:
    # Only the practical reading admits the outcome-dependent net stop.
    shots: list[dict[str, Any]] = [
        {
            "id": f"s-{event_id}",
            "hitter": {"side": "B"},
            "outcome": {"result": result, "kind": "reference", "source": source, "holdReason": hold},
            "practicalPopulation": {"side": "B", "stroke": "volley_forehand"},
            "practicalOutcome": {"result": result, "sources": []},
        }
        for event_id, result, source, hold in (
            (650, "other", "estimated_shot_failure", None),
            (651, "legal", "geometry_line_call_candidate", None),
            (652, "net_error", "annotated_net_stop", "outcome_dependent_confirmation"),
        )
    ]
    snapshots = [
        {
            "id": index,
            "metric_id": metric,
            "subject_type": "team",
            "subject_id": "B",
            "numerator": len(misses),
            "denominator": 2,
            "source_ids": {"denominator_ball_event_ids": [650, 651], "numerator_ball_event_ids": misses},
            "filters": {
                "bins": {"stroke": "volley_forehand"},
                "confirmation_evidence": {
                    "practical_estimate": {"numerator": practical_misses, "denominator": 3},
                },
            },
        }
        for index, (metric, misses, practical_misses) in enumerate((
            ("shot.miss_rate", [650], 2),
            ("shot.net_error_rate", [], 1),
            ("shot.out_long_rate", [], 0),
            ("shot.out_wide_rate", [], 0),
            ("shot.out_both_rate", [], 0),
        ))
    ]
    _compare_practical_miss_rates(shots, snapshots)
    _compare_miss_numerators(shots, snapshots)

    with pytest.raises(ValueError, match="miss counts"):
        _compare_miss_numerators(shots, [{**snapshots[0], "denominator": 3}])
    with pytest.raises(ValueError, match="practical miss counts"):
        _compare_practical_miss_rates([shots[0], shots[2]], snapshots)

    shots[0]["practicalOutcome"]["result"] = "legal"
    with pytest.raises(ValueError, match="practical miss counts"):
        _compare_practical_miss_rates(shots, snapshots)
    shots[0]["outcome"]["holdReason"] = "outcome_dependent_confirmation"
    with pytest.raises(ValueError, match="unavailable result for s-650"):
        _compare_miss_numerators(shots, snapshots)
