"""Read published saved-train authority without restoring the retired importer."""

import copy

import pytest

from src.synthetic_data_generation.dataset.court.scale.validation import (
    validate_plan_geometry,
)
from tests.support.synthetic_data_generation.dataset.court.saved_train_scale_fixtures import (
    common_sample_geometry,
)
from tests.support.synthetic_data_generation.dataset.court.saved_train_scale_fixtures import (
    saved_plan_authority as saved_plan_authority,
)


@pytest.mark.parametrize(
    "mutation",
    [
        "split",
        "curve",
        "center",
        "view",
        "recipe",
        "id",
        "ordinal",
        "source_split",
        "duplicate_source_group",
        "replay_rule",
    ],
)
def test_saved_train_rejects_changed_authority(
    mutation, saved_plan_authority, multi_court_layout
):
    plan = copy.deepcopy(saved_plan_authority)
    group = plan["trajectory_groups"][0]
    if mutation == "split":
        group["provenance"]["saved_group"]["split"] = "test"
    elif mutation == "curve":
        group["curve"]["parameters"]["phase"] = 0.0
    elif mutation == "center":
        group["curve"]["scene_from_local"][3] = 0.5
    elif mutation == "view":
        group["view"]["hfov_degrees"] = 75.0
    elif mutation == "recipe":
        plan["recipe"]["width"] = 81
    elif mutation == "id":
        group["trajectory_id"] = "0" * 64
    elif mutation == "ordinal":
        group["ordinal"] = True
    elif mutation == "source_split":
        plan["saved_source"]["trajectory_groups"][0]["split"] = "validation"
    elif mutation == "duplicate_source_group":
        plan["saved_source"]["trajectory_groups"][1]["trajectory"][
            "trajectory_group_id"
        ] = "group-0"
    elif mutation == "replay_rule":
        plan["saved_replay_rule"] = "unknown"
    else:
        raise AssertionError(mutation)
    common_sample_geometry(plan, multi_court_layout)
    with pytest.raises(ValueError, match="Saved (train|source)"):
        validate_plan_geometry(plan, multi_court_layout)
