"""Hand-counted grading and level selection for the preregistered thresholds."""

from assessment_inputs import ReferencePoint, _match_point, compare_depth, event_lineage
from assessment_rules import (
    MetricRule,
    choose_levels,
    compare_metric,
    grade_confirmations,
    introduced_criterion,
    joint_status,
)


def test_new_and_changed_wrong_values_are_attributed_to_the_intervention() -> None:
    truth = {
        "past_error": 0,
        "changed_error": 0,
        "new_error": 0,
        "lost": 0,
        "new_correct": 0,
        "missing_truth": None,
    }
    control = {"past_error": 1, "changed_error": 1, "lost": 0}
    trial = {
        "past_error": 1,
        "changed_error": 2,
        "new_error": 1,
        "new_correct": 0,
        "missing_truth": 3,
    }
    result = grade_confirmations(truth, control, trial)
    assert result["introduced_wrong_points"] == ["changed_error", "new_error"]
    assert result["introduced_wrong"] == {"numerator": 2, "denominator": 4, "pct": 50.0}
    assert result["absolute_trial"]["numerator"] == 3
    assert result["common_difference_pp"] == 0
    assert result["newly_confirmed_wrong"] == result["newly_confirmed_correct"] == 1
    assert result["lost_confirmations"] == 1
    assert introduced_criterion(result, 1)["status"] == "fail"


def test_scoring_requires_a_scorable_trial_confirmation_even_if_control_was_empty() -> (
    None
):
    truth = {"clip": "A"}
    result = grade_confirmations(truth, {}, {"clip": "A"})
    assert result["coverage_relative"]["pct"] is None
    assert introduced_criterion(result, 1)["status"] == "pass"
    result = grade_confirmations(truth, {"clip": "A"}, {})
    check = introduced_criterion(result, 1)
    assert check["applicable"] and check["status"] == "undetermined"
    result = grade_confirmations(truth, {}, {})
    assert not introduced_criterion(result, 1)["applicable"]


def cell(kind: str, numerator: int, denominator: int) -> dict:
    return {
        "value": {
            "estimate_kind": kind,
            "numerator": numerator,
            "denominator": denominator,
            "value": numerator / denominator if kind == "reference" else None,
        }
    }


def test_only_paired_eligible_scalars_and_bound_availability_are_used() -> None:
    control = {
        "wide": cell("reference", 5, 20),
        "narrow": cell("reference", 19, 20),
        "bound": cell("bounds", 0, 0),
    }
    trial = {
        "wide": cell("reference", 7, 20),
        "narrow": cell("reference", 0, 19),
        "bound": cell("bounds", 0, 0),
    }
    rule = MetricRule("serve", 10, 20, 95)
    result = compare_metric(control, trial, rule)
    assert result["coverage"]["relative"]["pct"] == 100
    assert result["comparable_scalars"] == 1
    assert result["scalar_differences"] == {"wide": 10.0}
    assert joint_status(result["checks"]) == "pass"
    trial["wide"] = cell("unavailable", 0, 0)
    result = compare_metric(control, trial, rule)
    assert result["lost_available_keys"] == ["wide"]
    assert result["checks"][0]["status"] == "fail"
    assert (
        result["checks"][1]["status"] == "undetermined"
        and result["checks"][1]["applicable"]
    )


def test_levels_stop_at_the_first_nonpass_and_handle_edge_cases() -> None:
    levels = [
        (0.1, "pass"),
        (0.2, "undetermined"),
        (0.3, "pass"),
        (0.4, "fail"),
    ]
    result = choose_levels(levels)
    assert result["selected"] == [0.1, 0.2]
    assert result["first_fail"] == 0.4
    assert result["other_passing_levels"] == [0.3]
    assert choose_levels([(level, "pass") for level, _ in levels])["selected"] == [
        0.3,
        0.4,
    ]
    assert choose_levels([(level, "undetermined") for level, _ in levels])[
        "selected"
    ] == [0.1, 0.2]
    assert (
        joint_status(
            [
                {"status": "pass", "applicable": True},
                {"status": "undetermined", "applicable": False},
            ]
        )
        == "pass"
    )


def test_scoring_requires_one_observed_point_containing_the_serve() -> None:
    truth = ReferencePoint("train", "A", None, "ai_draft", None, 7, 20)
    first = {"start_frame": 3, "end_frame": 7}
    second = {"start_frame": 7, "end_frame": 21}
    assert _match_point("observed", truth, [first, second]) == (
        None,
        "multiple_observed_points",
    )
    assert _match_point("observed", truth, [second]) == (second, None)
    assert _match_point("observed", truth, [{"start_frame": 8, "end_frame": 21}]) == (
        None,
        "no_observed_point_at_anchor",
    )


def test_edited_shot_identity_counts_only_depth_on_the_same_original_shot() -> None:
    alignment = [
        {"original_frame": 10, "kind": "shot", "selected_frame": 11},
        {"original_frame": 20, "kind": "shot", "selected_frame": None},
    ]
    before, before_held = event_lineage(
        alignment,
        {
            "checked_destination_evidence": [
                {"frame": 11, "kind": "shot", "supported": True}
            ],
            "edits": [],
        },
    )
    trial, trial_held = event_lineage(
        alignment,
        {
            "checked_destination_evidence": [
                {"frame": 16, "kind": "shot", "supported": True},
                {"frame": 25, "kind": "shot", "supported": False},
            ],
            "edits": [
                {"original": [10, "shot"], "action": "shifted", "after": [16, "shot"]},
                {"original": [20, "shot"], "action": "shifted", "after": [25, "shot"]},
            ],
        },
    )
    assert before_held == trial_held == {(20, "shot")}
    shots = {"clip": {11: {"depth_m": 2}}}
    edited = {"clip": {12: {"depth_m": 5}, 16: {"depth_m": None}}}
    result = compare_depth(shots, edited, ["clip"], {"clip": before}, {"clip": trial})
    assert result["counts"]["new_shots"] == 1
    assert result["coverage_relative"]["pct"] == 0
    assert result["units"][0]["trial_frame"] == 16
