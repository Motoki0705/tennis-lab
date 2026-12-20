import copy

from src.synthetic_data_generation.dataset.court.scale.validation import (
    validate_plan_geometry,
)
from tests.support.synthetic_data_generation.dataset.court.saved_train_scale_fixtures import (
    common_sample_geometry,
)
from tests.support.synthetic_data_generation.dataset.court.saved_train_scale_fixtures import (
    saved_plan_authority as saved_plan_authority,
)
from tests.unit.synthetic_data_generation.dataset.court.conftest import (
    multi_court_layout as multi_court_layout,
)


def test_saved_train_plan_preserves_original_train_geometry(
    saved_plan_authority, multi_court_layout
):
    plan = copy.deepcopy(saved_plan_authority)
    common_sample_geometry(plan, multi_court_layout)
    records = validate_plan_geometry(plan, multi_court_layout)
    assert records
    assert {record["split"] for record in records.values()} == {"train"}
    assert {
        g["provenance"]["saved_group"]["trajectory"]["trajectory_group_id"]
        for g in plan["trajectory_groups"]
    } == {"group-0", "group-2"}
    for group in plan["trajectory_groups"]:
        assert group["view"]["hfov_degrees"] == 45.0
        assert group["curve"]["parameters"]["orientation"] == 0.7
        assert group["curve"]["parameters"]["phase"] == 1.1
