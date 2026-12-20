"""Compare full Hydra presets with the original camera planner and arc sampler."""

from dataclasses import replace

import numpy as np
import pytest

from src.synthetic_data_generation.alignment.contracts import MetricSceneAdapter
from src.synthetic_data_generation.dataset.court.components.camera_sampling.sampling import (
    sample_uniform_arc_length,
)
from src.synthetic_data_generation.dataset.court.components.camera_sampling.selection import (
    build_court_dataset_plan,
)
from src.synthetic_data_generation.dataset.court.contracts import (
    OrbitSamplingPolicy,
    OrbitShape,
)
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
from tests.unit.synthetic_data_generation.dataset.court.conftest import (
    captured_cameras as captured_cameras,
)
from tests.unit.synthetic_data_generation.dataset.court.conftest import (
    identity_metric_adapter as identity_metric_adapter,
)
from tests.unit.synthetic_data_generation.dataset.court.conftest import (
    multi_court_layout as multi_court_layout,
)


def test_grid_replay_retains_common_camera_target_and_projection(
    captured_cameras, multi_court_layout
):
    kwargs = inputs(
        TrajectoryMethod.GRID_BUDGET_REPLAY, captured_cameras, multi_court_layout
    )
    coarse = assert_stable_projection(kwargs)
    original = build_court_dataset_plan(
        scene_id="fixture",
        profile="test",
        cameras=kwargs["cameras"],
        layout=multi_court_layout,
        configuration=kwargs["replay_configuration"],
        metric_adapter=MetricSceneAdapter.from_nht_scene_from_metric_scene(np.eye(4)),
    )
    by_id = {g.trajectory.trajectory_id: g for g in original.groups}
    for candidate in coarse["trajectory_groups"]:
        group = by_id[candidate["provenance"]["saved_trajectory"]["trajectory_id"]]
        assert candidate["provenance"]["saved_trajectory"] == group.trajectory.to_dict()
        assert candidate["provenance"]["saved_view"] == group.views[0].to_dict()
        assert (
            candidate["provenance"]["replay_rule_version"]
            == "saved_preset_parameterization_v2"
        )


@pytest.mark.parametrize("preset", ["v3", "sfm_bounded"])
def test_grid_replay_preserves_nonplanar_circle_xyz_at_every_arc_point(
    preset, captured_cameras, multi_court_layout, identity_metric_adapter
):
    kwargs = inputs(
        TrajectoryMethod.GRID_BUDGET_REPLAY,
        captured_cameras,
        multi_court_layout,
        preset,
    )
    config = kwargs["replay_configuration"]
    # Both legacy vertical frequencies must have a non-trivial saved phase.
    config = replace(config, sampling=replace(config.sampling, seed=1))
    kwargs["replay_configuration"] = config
    original = build_court_dataset_plan(
        scene_id="fixture",
        profile="test",
        cameras=kwargs["cameras"],
        layout=multi_court_layout,
        configuration=config,
        metric_adapter=identity_metric_adapter,
    )
    policy = OrbitSamplingPolicy.from_configuration(config.sampling)
    # Match the legacy arc table and counts so every stored camera is comparable.
    kwargs["recipe"] = replace(
        kwargs["recipe"],
        arc_intervals=4096,
        base_step_m=policy.max_arc_step_m,
        minimum_points=policy.minimum_sample_count,
        count_multiple=policy.sample_count_multiple,
    )
    replay = build_candidate_plan(
        **kwargs, trajectory_count=len(original.groups), density_level=0
    )
    by_id = {g.trajectory.trajectory_id: g for g in original.groups}
    checked = set()
    for candidate in replay["trajectory_groups"]:
        group = by_id[candidate["provenance"]["saved_trajectory"]["trajectory_id"]]
        spec = group.trajectory
        if spec.shape is not OrbitShape.CIRCLE or spec.vertical_amplitude_m == 0:
            continue
        if spec.orientation_radians == 0 or spec.vertical_phase_radians == 0:
            continue
        old_path = sample_uniform_arc_length(spec, group.center, policy)
        positions = np.asarray(
            [s["camera"]["camera_to_scene"] for s in candidate["samples"]]
        ).reshape(-1, 4, 4)[:, :3, 3]
        np.testing.assert_allclose(
            positions, old_path.points_scene_m, rtol=0, atol=1e-9
        )
        checked.add(spec.vertical_cycles)
    assert checked
