from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from src.tasks.blcs.generate_dataset.simulation.ball_physics import (
    BallPhysics,
    PhysicsConfig,
)
from src.tasks.blcs.generate_dataset.simulation.cell_manager import CellManager
from src.tasks.blcs.generate_dataset.simulation.targeted_velocity_sampler import (
    TargetedVelocityConfig,
    TargetedVelocitySampler,
)
from tests.support.tasks.blcs.flight import fly_to_ground


def test_net_height_uses_only_the_canonical_court_utility_path() -> None:
    assert not hasattr(BallPhysics, "_net_height_at_x")
    assert not hasattr(TargetedVelocitySampler, "_net_height_at_x")


def _config(*, max_ballistic_apex_height_m: float) -> TargetedVelocityConfig:
    return TargetedVelocityConfig(
        drive_elevation_range_deg=(5.0, 25.0),
        lob_elevation_range_deg=(35.0, 70.0),
        lob_probability=0.0,
        max_ballistic_apex_height_m=max_ballistic_apex_height_m,
        gravity=9.81,
        net_elevation_step_deg=2.0,
        landing_refine_enabled=True,
        landing_refine_max_iters=14,
        landing_refine_tolerance_m=0.25,
        landing_sim_max_frames=1200,
        target_margin_m=0.35,
        serve_speed_range=(25.0, 40.0),
        serve_topspin_range=(100.0, 200.0),
        serve_sidespin_range=(-50.0, 50.0),
        serve_gyrospin_range=(-20.0, 20.0),
        serve_landing_depth_range=(3.0, 6.0),
        serve_elevation_range_deg=(-12.0, 15.0),
        serve_max_draws=50,
    )


def _sampler(config: TargetedVelocityConfig) -> TargetedVelocitySampler:
    return TargetedVelocitySampler(
        cell_manager=Mock(),
        config=config,
        device="cpu",
    )


def test_high_lob_is_resolved_at_apex_limit_without_changing_target() -> None:
    config = _config(max_ballistic_apex_height_m=8.0)
    sampler = _sampler(config)
    start = torch.tensor([0.0, -12.0, 1.0])
    target = torch.tensor([2.0, 12.0, 0.0])

    velocity = sampler.compute_velocity_to_target(
        start,
        target,
        from_side="near",
        elevation_deg=70.0,
    )

    gravity = config.gravity
    apex = float(start[2]) + float(velocity[2]) ** 2 / (2.0 * gravity)
    flight_time = (
        float(velocity[2])
        + math.sqrt(float(velocity[2]) ** 2 + 2.0 * gravity * float(start[2]))
    ) / gravity
    landing_xy = start[:2] + velocity[:2] * flight_time
    assert apex == pytest.approx(config.max_ballistic_apex_height_m, abs=1e-5)
    torch.testing.assert_close(landing_xy, target[:2], atol=1e-5, rtol=1e-5)


def test_apex_limit_must_be_positive() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        _sampler(_config(max_ballistic_apex_height_m=0.0))


def test_full_physics_refinement_fails_when_no_landing_is_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = replace(
        _config(max_ballistic_apex_height_m=8.0),
        landing_refine_max_iters=1,
    )
    sampler = _sampler(config)
    monkeypatch.setattr(
        sampler,
        "_simulate_landing",
        Mock(
            return_value=SimpleNamespace(
                hit_net=True,
                net_pos=torch.tensor([0.0, 0.0, 0.5]),
                bounce_pos=None,
            )
        ),
    )

    with pytest.raises(RuntimeError, match="requested-side tolerance"):
        sampler.compute_velocity_to_target(
            torch.tensor([0.0, -12.0, 1.0]),
            torch.tensor([0.0, 12.0, 0.0]),
            from_side="near",
            elevation_deg=20.0,
            physics=Mock(),
        )


@pytest.mark.parametrize(
    ("from_side", "target", "wrong_side_bounce"),
    [
        (
            "far",
            (4.50869607925415, -0.6014842391014099, 0.0),
            (4.6300435066223145, 0.013850942254066467, 0.0),
        ),
        (
            "near",
            (-4.50869607925415, 0.6014842391014099, 0.0),
            (-4.6300435066223145, -0.013850942254066467, 0.0),
        ),
    ],
)
def test_unconverged_near_centre_line_bounce_is_never_returned(
    monkeypatch: pytest.MonkeyPatch,
    from_side: str,
    target: tuple[float, float, float],
    wrong_side_bounce: tuple[float, float, float],
) -> None:
    config = replace(
        _config(max_ballistic_apex_height_m=8.0),
        landing_refine_max_iters=1,
    )
    sampler = TargetedVelocitySampler(
        cell_manager=CellManager(),
        config=config,
        device="cpu",
    )
    candidate = torch.tensor([1.0, 2.0, 3.0])
    monkeypatch.setattr(
        sampler,
        "_compute_velocity_to_target_once",
        Mock(return_value=candidate),
    )
    monkeypatch.setattr(
        sampler,
        "_simulate_landing",
        Mock(
            return_value=SimpleNamespace(
                hit_net=False,
                net_pos=None,
                bounce_pos=torch.tensor(wrong_side_bounce),
            )
        ),
    )

    with pytest.raises(RuntimeError, match="requested-side tolerance"):
        sampler.compute_velocity_to_target(
            torch.tensor([0.0, 10.0 if from_side == "far" else -10.0, 1.0]),
            torch.tensor(target),
            from_side=from_side,
            elevation_deg=20.0,
            physics=Mock(),
        )


def test_refinement_margin_must_exceed_tolerance() -> None:
    with pytest.raises(ValueError, match="cannot cross a discrete cell boundary"):
        TargetedVelocitySampler(
            cell_manager=CellManager(),
            config=replace(
                _config(max_ballistic_apex_height_m=8.0),
                target_margin_m=0.25,
            ),
            device="cpu",
        )


def test_sampled_target_clearance_is_checked_before_velocity_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = CellManager()
    sampler = TargetedVelocitySampler(
        cell_manager=manager,
        config=_config(max_ballistic_apex_height_m=8.0),
        device="cpu",
    )
    monkeypatch.setattr(
        manager,
        "sample_bounce_position_in_cell",
        Mock(return_value=torch.tensor([-1.0, 0.2, 0.0])),
    )

    with pytest.raises(ValueError, match="cell-boundary clearance"):
        sampler.sample_velocity_for_target_cell(
            start_pos=torch.tensor([0.0, -10.0, 1.0]),
            target_cell=0,
            target_side="far",
            from_side="near",
        )


def test_target_side_must_be_opposite_from_side() -> None:
    sampler = TargetedVelocitySampler(
        cell_manager=CellManager(),
        config=_config(max_ballistic_apex_height_m=8.0),
        device="cpu",
    )

    with pytest.raises(ValueError, match="target_side must be opposite"):
        sampler.sample_velocity_for_target_cell(
            start_pos=torch.tensor([0.0, -10.0, 1.0]),
            target_cell=0,
            target_side="near",
            from_side="near",
        )


@pytest.mark.parametrize("sidespin", [-150.0, 150.0])
@pytest.mark.parametrize("forward", [1.0, -1.0])
def test_serve_launch_lands_on_target_under_drag_spin_and_wind(
    forward: float, sidespin: float
) -> None:
    physics = PhysicsConfig(
        gravity=9.8,
        k_drag=0.02,
        k_magnus=0.002,
        surface="hard",
        alpha_net=0.3,
        alpha_net_cord=0.05,
        alpha_fence=0.3,
        net_half_thickness=0.03,
        net_cord_radius=0.03,
        dt=1 / 240,
        use_drag=True,
        use_magnus=True,
        wind=(2.0, -2.0, 0.0),
        k_drag_range=None,
        k_magnus_range=None,
        wind_speed_range=None,
        wind_direction_range_deg=None,
        surface_choices=None,
    )
    start = torch.tensor([3.0, -forward * 11.6, 2.6])
    target = torch.tensor([-2.0, forward * 5.0, 0.0])
    # Topspin about the axis to the left of travel, which is -x for +y travel.
    spin = torch.tensor([-forward * 150.0, 0.0, sidespin])

    velocity = _sampler(_config(max_ballistic_apex_height_m=8.0))._solve_serve_velocity(
        start_pos=start,
        target_pos=target,
        speed=33.0,
        spin=spin,
        physics=BallPhysics(physics),
    )

    assert velocity is not None
    assert float(velocity.norm()) == pytest.approx(33.0, abs=1e-3)
    _, landing = fly_to_ground(
        start.numpy(), velocity.numpy(), spin.numpy(), physics
    )
    # Turning the heading against the drift, here over 2 m, changes what spin and
    # wind do a little. A missing or reversed force would miss by far more.
    assert landing[:2] == pytest.approx(target[:2].numpy(), abs=0.25)
