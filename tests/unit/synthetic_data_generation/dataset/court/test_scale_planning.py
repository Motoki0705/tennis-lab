import pytest

from src.synthetic_data_generation.dataset.court.scale.core import (
    TrajectoryMethod,
)
from src.synthetic_data_generation.dataset.court.scale.planning import (
    build_candidate_plan,
)
from tests.support.synthetic_data_generation.scale_planning import (
    assert_stable_projection,
    inputs,
)


@pytest.mark.parametrize(
    "method",
    [
        m
        for m in TrajectoryMethod
        if m
        not in (
            TrajectoryMethod.SAVED_TRAIN_TRAJECTORIES,
            TrajectoryMethod.GRID_BUDGET_REPLAY,
        )
    ],
)
def test_every_method_retains_common_camera_target_and_projection(
    method, captured_cameras, multi_court_layout
):
    assert_stable_projection(inputs(method, captured_cameras, multi_court_layout))


def test_method_requires_explicit_selection_and_no_fallback(
    captured_cameras, multi_court_layout
):
    kwargs = inputs(
        TrajectoryMethod.STRATIFIED_COUNTER, captured_cameras, multi_court_layout
    )
    with pytest.raises(ValueError, match="explicit"):
        build_candidate_plan(
            **{**kwargs, "method": "unknown"}, trajectory_count=1, density_level=0
        )
    with pytest.raises(ValueError, match="reading/validation only"):
        build_candidate_plan(
            **{**kwargs, "method": TrajectoryMethod.SAVED_TRAIN_TRAJECTORIES},
            trajectory_count=1,
            density_level=0,
        )
    with pytest.raises(ValueError, match="exactly"):
        build_candidate_plan(
            **{**kwargs, "method": TrajectoryMethod.GRID_BUDGET_REPLAY},
            trajectory_count=1,
            density_level=0,
        )
    # No admissible open pairs: fail as an exhausted sequence, never borrow an orbit.
    with pytest.raises(ValueError, match="exhausted"):
        build_candidate_plan(
            **{
                **kwargs,
                "method": TrajectoryMethod.OPEN_BEZIER,
                "cameras": captured_cameras,
            },
            trajectory_count=1,
            density_level=0,
        )
