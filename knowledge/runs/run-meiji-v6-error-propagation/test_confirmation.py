"""Check the frozen condition order and contact scoring from a stored replay."""

import numpy as np
import pytest
from assessment_rules import choose_levels
from freeze import selected_conditions
from pilot import AnnotatedContacts
from plan import read_plan
from score_confirmation import score_contacts


def test_condition_list_covers_controls_and_each_selected_level_once() -> None:
    plan = read_plan()
    decisions = {
        axis: {
            **choose_levels(statuses := [(level, "pass") for level in levels]),
            "ordered_statuses": statuses,
        }
        for axis, levels in plan.settings["levels"].items()
    }
    cases = selected_conditions(plan, decisions)
    assert len(cases) == len({case.label for case in cases}) == 48
    assert [case.label for case in cases[:7]] == [
        "B-control-0-s42",
        "B-control-0-s43",
        "B-control-0-s44",
        "E-control-0-s42",
        "E-control-0-s43",
        "E-control-0-s44",
        "B1-5-s42",
    ]
    decisions["B1"]["selected"] = [2, 5]
    with pytest.raises(ValueError, match="preregistered rule"):
        selected_conditions(plan, decisions)


def test_frozen_contact_scoring_uses_distinct_detector_and_reference_coverage() -> None:
    expected = AnnotatedContacts(
        np.arange(16) < 12,
        ((3, "shot"), (10, "shot"), (5, "bounce")),
        "reference",
    )
    captured = {
        "frames": 16,
        "coverage": [[0, 9], [12, 16]],
        "eligible": [[4, "shot"], [6, "shot"], [14, "shot"], [5, "bounce"]],
    }
    report = score_contacts(captured, expected)
    assert report["shot"] == {
        "tp": 1,
        "fp": 1,
        "fn": 1,
        "offset_frames": [1],
        "fn_outside_detector_coverage": 1,
        "prediction_outside_reference_coverage": 1,
    }
    assert report["bounce"]["tp"] == 1
    captured["eligible"].append([9, "shot"])
    with pytest.raises(ValueError, match="replay coverage"):
        score_contacts(captured, expected)
