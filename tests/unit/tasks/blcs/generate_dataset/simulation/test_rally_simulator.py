"""Focused return-side invariants for BLCS rally construction."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir

from src.tasks.blcs.generate_dataset.config import build_generator_config
from src.tasks.blcs.generate_dataset.scene_generator import GeneratorConfig
from src.tasks.blcs.generate_dataset.simulation.ball_physics import BallState
from src.tasks.blcs.generate_dataset.simulation.cell_manager import (
    CellManager,
    ShotCategory,
)
from src.tasks.blcs.generate_dataset.simulation.rally_simulator import (
    InitialConditionResult,
    RallyConfig,
    RallySimulator,
    ShotType,
)
from src.tasks.blcs.generate_dataset.simulation.targeted_velocity_sampler import (
    is_retryable_full_physics_rejection,
)
from src.utils.schema.court import net_height_at_x
from tests.support.tasks.blcs.flight import fly_to_ground

_CONFIG_DIR = Path("src/tasks/blcs/configs").resolve()


@pytest.fixture(scope="module")
def shipped() -> GeneratorConfig:
    with initialize_config_dir(config_dir=str(_CONFIG_DIR), version_base="1.3"):
        return build_generator_config(compose(config_name="generate_dataset"))


def _serve(
    config: GeneratorConfig, from_side: str, seed: int
) -> tuple[RallySimulator, InitialConditionResult]:
    torch.manual_seed(seed)
    simulator = RallySimulator(
        physics_config=config.physics.sample(),
        rally_config=config.rally,
        cell_manager=CellManager(),
        targeted_velocity_config=config.targeted_velocity,
        device="cpu",
    )
    return simulator, simulator.sample_initial_condition(0, from_side, ShotType.SERVE)


def test_no_ball_passes_through_the_net(shipped: GeneratorConfig) -> None:
    """Every way of flying a shot notices a ball that reaches the net below its top."""
    simulator = RallySimulator(
        physics_config=replace(shipped.physics, wind=(0.0, 0.0, 0.0)),
        rally_config=shipped.rally,
        cell_manager=CellManager(),
        targeted_velocity_config=shipped.targeted_velocity,
        device="cpu",
    )
    for index in range(40):  # vary where the steps fall relative to the net
        shot = BallState(
            position=torch.tensor([-4.0 + 0.2 * index, -3.0 - 0.013 * index, 0.6]),
            velocity=torch.tensor([0.3, 18.0 + 0.61 * index, 0.8]),
            spin=torch.zeros(3),
        )
        single = simulator.simulate_shot(shot, from_cell=0, from_side="near")
        assert single.category is ShotCategory.DIRECT_NET
        rally = simulator._simulate_single_shot(
            shot, from_cell=0, from_side="near", max_frames=240
        )
        assert rally["hit_net_before_bounce"]
        aimed = simulator.targeted_velocity_sampler._simulate_landing(
            shot.position, shot.velocity, None, simulator.physics
        )
        assert aimed.hit_net


def test_return_spin_favours_no_sideline(shipped: GeneratorConfig) -> None:
    """Balls that fly straight down the court bounce to both sides equally often and far."""
    simulator, _ = _serve(shipped, "near", 5)
    torch.manual_seed(5)
    kicks = []
    for index in range(400):
        state = BallState(
            position=torch.tensor([0.0, 0.0, -0.01]),
            velocity=torch.tensor([0.0, 16.0 if index % 2 else -16.0, -6.0]),
            spin=simulator._sample_spin(),
        )
        bounced, hit_ground = simulator.physics.handle_bounce(state)
        assert hit_ground
        kicks.append(float(bounced.velocity[0]))
    assert abs(np.mean(kicks)) < 0.1
    assert np.std(kicks) > 0.2  # the spin does turn the ball


def _timing_simulator() -> RallySimulator:
    simulator = object.__new__(RallySimulator)
    simulator.rally_config = RallyConfig(
        z_range=(0.8, 1.4),
        spin_x_range=(-1.0, 1.0),
        spin_y_range=(-1.0, 1.0),
        spin_z_range=(-1.0, 1.0),
        max_sim_frames=120,
        output_fps=30,
        sim_fps=120,
        max_rallies=4,
        max_total_frames=240,
        hit_timing_range=(0.2, 0.8),
        return_z_range=(0.8, 1.4),
        serve_probability=0.0,
        serve_contact_x_range=(0.5, 1.0),
        serve_contact_behind_baseline_range=(-0.5, 0.0),
        serve_contact_z_range=(2.3, 2.6),
        toss_release_z_range=(1.5, 1.7),
        toss_vz_range=(6.0, 6.5),
        toss_xy_noise_range=(-0.1, 0.1),
        toss_max_frames=180,
        volley_probability=0.0,
        normal_return_probability=1.0,
        late_return_probability=0.0,
        out_court_target_probability=0.0,
    )
    simulator.cell_manager = CellManager()
    return simulator


@pytest.mark.parametrize(
    ("target_side", "y_values"),
    [
        ("far", (-4.3, -1.0, 0.2, 2.0, 5.4)),
        ("near", (4.3, 1.0, -0.2, -2.0, -5.4)),
    ],
)
def test_volley_timing_with_missing_net_event_uses_requested_side_only(
    target_side: str,
    y_values: tuple[float, ...],
) -> None:
    simulator = _timing_simulator()
    trajectory = [torch.tensor([0.0, y, 1.0]) for y in y_values]

    torch.manual_seed(695)
    first = simulator._sample_return_timing(
        return_type="volley",
        target_side=target_side,
        t_net_sim=-1,
        t_bounce1_sim=len(trajectory),
        t_bounce2_sim=-1,
        t_bounce3_sim=-1,
        trajectory_sim=trajectory,
    )
    torch.manual_seed(695)
    repeated = simulator._sample_return_timing(
        return_type="volley",
        target_side=target_side,
        t_net_sim=-1,
        t_bounce1_sim=len(trajectory),
        t_bounce2_sim=-1,
        t_bounce3_sim=-1,
        trajectory_sim=trajectory,
    )

    assert first == repeated
    assert simulator.cell_manager.is_position_in_cell_grid(
        trajectory[first], target_side
    )


def test_return_timing_rejects_a_window_outside_the_requested_side() -> None:
    simulator = _timing_simulator()
    trajectory = [torch.tensor([0.0, y, 1.0]) for y in (-4.3, -3.0, -2.0)]

    with pytest.raises(RuntimeError, match="requested canonical court side"):
        simulator._sample_return_timing(
            return_type="volley",
            target_side="far",
            t_net_sim=-1,
            t_bounce1_sim=len(trajectory),
            t_bounce2_sim=-1,
            t_bounce3_sim=-1,
            trajectory_sim=trajectory,
        )


def test_missing_second_bounce_window_is_one_simulated_second() -> None:
    simulator = _timing_simulator()
    first_bounce = 10
    last_in_window = first_bounce + simulator.rally_config.sim_fps
    trajectory = [torch.tensor([0.0, -2.0, 1.0]) for _ in range(last_in_window + 1)]
    trajectory.append(torch.tensor([0.0, 2.0, 1.0]))

    with pytest.raises(RuntimeError, match="requested canonical court side"):
        simulator._sample_return_timing(
            return_type="normal",
            target_side="far",
            t_net_sim=5,
            t_bounce1_sim=first_bounce,
            t_bounce2_sim=-1,
            t_bounce3_sim=-1,
            trajectory_sim=trajectory,
        )


@pytest.mark.parametrize(("from_side", "forward"), [("near", 1.0), ("far", -1.0)])
def test_shipped_serves_are_legal_and_look_like_measured_serves(
    shipped: GeneratorConfig, from_side: str, forward: float
) -> None:
    """The bounds are the measured 5-95% of overhead serves, widened to round numbers."""
    for seed in range(8):
        simulator, serve = _serve(shipped, from_side, seed)
        contact = serve.initial_state.position.numpy()
        velocity = serve.initial_state.velocity.numpy()
        spin = serve.initial_state.spin.numpy()
        crossing, landing = fly_to_ground(
            contact, velocity, spin, simulator.physics_config
        )

        # The toss ends where the ball is struck, on its way down.
        assert np.array_equal(serve.pre_positions_sim[-1].numpy(), contact)
        assert serve.pre_velocities_sim[-1][2] < 0
        assert max(float(p[2]) for p in serve.pre_positions_sim) < 4.5
        assert 2.3 <= contact[2] <= 2.8
        assert -1.2 - 1e-4 <= -forward * contact[1] - 11.885 <= 0.2 + 1e-4

        assert 22.0 - 1e-3 <= np.linalg.norm(velocity) <= 45.0 + 1e-3
        travel = np.array([velocity[0], velocity[1], 0.0])
        # Topspin about the axis to the left of travel presses the ball down.
        topspin = spin @ np.cross([0.0, 0.0, 1.0], travel / np.linalg.norm(travel))
        assert 30.0 < topspin < 320.0

        # Diagonal service box; the stored bounce may be one step (0.19 m) late.
        assert crossing[2] > net_height_at_x(float(crossing[0])) - 0.02
        assert 3.0 - 0.25 <= forward * landing[1] <= 6.05 + 0.05
        assert 0.0 < -np.sign(contact[0]) * landing[0] < 4.115


def test_serve_repeats_for_the_same_seed_and_counts_its_draws(
    shipped: GeneratorConfig,
) -> None:
    first, second = (_serve(shipped, "near", 3)[1] for _ in range(2))

    assert torch.equal(first.initial_state.velocity, second.initial_state.velocity)
    assert torch.equal(first.initial_state.spin, second.initial_state.spin)
    assert torch.equal(
        torch.stack(first.pre_positions_sim), torch.stack(second.pre_positions_sim)
    )
    assert first.serve_draws == second.serve_draws
    assert first.serve_draws is not None and first.serve_draws >= 1


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"serve_speed_range": (8.0, 9.0)}, "no elevation in range"),
        ({"serve_landing_depth_range": (0.1, 0.2)}, "hits the net"),
    ],
)
def test_impossible_serve_stops_generation_with_the_reason(
    shipped: GeneratorConfig, change: dict[str, Any], reason: str
) -> None:
    launch = replace(shipped.targeted_velocity, serve_max_draws=3, **change)
    config = replace(shipped, targeted_velocity=launch)

    with pytest.raises(RuntimeError, match=r"serve_max_draws=3 draws") as error:
        _serve(config, "near", 0)

    assert f"'{reason}" in str(error.value)
    # The scene generator only retries this kind; anything else ends the run.
    assert not is_retryable_full_physics_rejection(error.value)


def test_toss_that_never_reaches_the_contact_heights_is_an_error(
    shipped: GeneratorConfig,
) -> None:
    low_toss = replace(shipped.rally, toss_vz_range=(1.0, 1.0))
    with pytest.raises(RuntimeError, match="never falls through 2.3-2.8 m"):
        _serve(replace(shipped, rally=low_toss), "near", 0)

    short_toss = replace(shipped.rally, toss_max_frames=120)
    with pytest.raises(RuntimeError, match="toss_max_frames=120"):
        _serve(replace(shipped, rally=short_toss), "near", 0)
