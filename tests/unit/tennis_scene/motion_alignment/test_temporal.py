"""Independent geometry, sparse derivatives, temporal noise and missing-data checks."""

import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Literal, get_args, get_origin, get_type_hints

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.optimize._numdiff import approx_derivative
from scipy.spatial.transform import Rotation

from src.tennis_scene.motion_alignment.configuration import PLACEMENT_SCHEMA
from src.tennis_scene.motion_alignment.temporal import (
    PlacementRejection,
    PlacementUnavailable,
    TemporalPlacementConfig,
    estimate_body_scale,
    fit_supported_track,
    fit_temporal_placement,
)
from src.tennis_scene.motion_alignment.temporal_objective import (
    PlacementObjective,
    rotation_steps,
)
from src.tennis_scene.motion_alignment.temporal_solver import WindowObjective


def test_placement_schema_matches_the_runtime_config_fields_and_types() -> None:
    field_types = get_type_hints(TemporalPlacementConfig)
    assert tuple(PLACEMENT_SCHEMA.fields) == tuple(field_types)
    schema_types: dict[object, tuple[type, ...]] = {
        bool: (bool,),
        int: (int,),
        float: (float, int),
        int | None: (int, type(None)),
        float | None: (float, int, type(None)),
    }
    for name, field_type in field_types.items():
        if get_origin(field_type) is Literal:
            allowed_types: tuple[type, ...] = tuple(
                dict.fromkeys(type(value) for value in get_args(field_type))
            )
        else:
            allowed_types = schema_types[field_type]
        assert PLACEMENT_SCHEMA.fields[name].expected_types == allowed_types


def test_local_window_penalty_uses_principal_yaw_and_active_rows() -> None:
    source: NDArray[np.float64] = np.zeros((6, 3, 3), np.float64)
    target = source.copy()
    weights = np.ones((6, 3))
    weights[[0, 1, 4, 5]] = 0
    state: NDArray[np.float64] = np.zeros((6, 4), np.float64)
    state[:, 0] = np.deg2rad([-120, -100, 290, 25, 60, 120])
    full = PlacementObjective(
        source, target, weights, 30, TemporalPlacementConfig(),
        yaw_excess=(np.deg2rad(45), np.deg2rad(10)),
    )
    block = WindowObjective(full, source, target, weights, state, 2, 4)
    initial = state[2:4].ravel().copy()
    values = block.residual(initial)
    np.testing.assert_allclose(values[-2:], [25 / (10 * np.sqrt(2)), 0])
    analytic = block.jacobian(initial).toarray()
    numeric = approx_derivative(block.residual, initial)
    np.testing.assert_allclose(analytic, numeric, atol=2e-7)
    np.testing.assert_allclose(analytic[-2, 0], -1 / (np.deg2rad(10) * np.sqrt(2)))
    assert not analytic[-1].any()


@pytest.mark.parametrize(
    ("window", "max_deg", "message"),
    [
        (8, None, "must be set together"),
        (None, 45, "must be set together"),
        (0, 45, "window_frames must be a positive integer"),
        (True, 45, "window_frames must be a positive integer"),
        (8, 181, "max_deg must be between"),
        (8, float("nan"), "max_deg must be between"),
    ],
)
def test_outlier_view_heading_gate_rejects_invalid_settings(
    window: Any, max_deg: Any, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        TemporalPlacementConfig(
            exclude_single_outlier_view=True,
            outlier_view_heading_window_frames=window,
            outlier_view_heading_max_deg=max_deg,
        )


def source_points(count: int) -> np.ndarray:
    rng = np.random.default_rng(42)
    pose = rng.normal(size=(17, 3)) * [0.3, 0.2, 0.5]
    pose -= pose[[11, 12]].mean(0)
    result: np.ndarray = np.asarray(np.repeat(pose[None], count, 0), dtype=np.float64)
    return result


def placed(
    source: np.ndarray, yaw: np.ndarray, root: np.ndarray, scale: float = 1.0
) -> np.ndarray:
    result: np.ndarray = np.asarray(
        scale
        * np.einsum(
            "tij,tkj->tki", Rotation.from_euler("z", yaw[:, None]).as_matrix(), source
        )
        + root[:, None],
        dtype=np.float64,
    )
    return result


def test_known_temporal_motion_and_scale_do_not_fit_travel_distance() -> None:
    source = source_points(31)
    yaw = np.linspace(2.9, 3.4, len(source))
    root = np.column_stack(
        (np.linspace(0, 25, len(source)), np.zeros(len(source)), np.ones(len(source)))
    )
    target = placed(source, yaw, root, 1.12)
    weight = np.ones(source.shape[:2])
    weight[::3, :5] = 0
    target[weight == 0] = np.nan
    cfg = TemporalPlacementConfig()
    scale, count = estimate_body_scale(source, target, weight, cfg)
    assert scale == pytest.approx(1.12) and count > 30
    fit = fit_temporal_placement(
        source, target, weight, scale=scale, fps=30.0, config=cfg
    )
    np.testing.assert_allclose(fit.joints, placed(source, yaw, root, 1.12), atol=1e-7)


@pytest.mark.parametrize(
    ("mode", "weight", "expected_weight"),
    [
        ("correction_yaw", None, 0.05),
        ("correction_yaw", 0.20, 0.20),
        ("off", None, 0.0),
        ("final_rotation", None, 0.05),
        ("final_rotation", 0.20, 0.20),
    ],
)
def test_sparse_jacobian_and_loss_match_independent_scalar_definition(
    mode: Literal["correction_yaw", "off", "final_rotation"],
    weight: float | None,
    expected_weight: float,
) -> None:
    rng = np.random.default_rng(71)
    source = source_points(4)
    target = source + rng.normal(size=source.shape) * 0.15
    weights = rng.uniform(0.2, 1.0, size=source.shape[:2])
    weights[1, :3] = 0
    target[weights == 0] = np.nan
    source_rotation = Rotation.from_rotvec(rng.normal(size=(4, 3)) * 0.3)
    cfg = TemporalPlacementConfig(orientation_mode=mode, orientation_weight=weight)
    objective = PlacementObjective(
        source, target, weights, 24.0, cfg, source_rotations=source_rotation.as_matrix()
    )
    params = rng.normal(size=(4, 4)) * 0.1
    numeric = approx_derivative(objective.residual, params.ravel(), method="3-point")
    np.testing.assert_allclose(
        objective.jacobian(params.ravel()).toarray(), numeric, atol=1e-7, rtol=1e-6
    )
    points = placed(source, params[:, 0], params[:, 1:])
    valid = weights > 0
    distance = ((points[valid] - target[valid]) / cfg.data_sigma_m) ** 2
    expected = (
        (np.sqrt(1 + distance.sum(-1)) - 1) * weights[valid]
    ).sum() / weights.sum()
    expected += (
        cfg.temporal_weight
        * (
            (np.diff(params[:, 1:], n=2, axis=0) * 24**2 / cfg.root_acceleration_sigma)
            ** 2
        ).mean()
    )
    if mode == "final_rotation":
        rotation = Rotation.from_euler("z", params[:, :1]) * source_rotation
        velocity = (rotation[1:] * rotation[:-1].inv()).as_rotvec() * 24
        acceleration_squared = np.sum((np.diff(velocity, axis=0) * 24) ** 2, axis=1)
    else:
        acceleration_squared = (np.diff(params[:, 0], n=2) * 24**2) ** 2
    expected += (
        expected_weight * acceleration_squared.mean() / cfg.yaw_acceleration_sigma**2
    )
    assert 0.5 * np.sum(objective.residual(params.ravel()) ** 2) == pytest.approx(
        expected
    )


def test_pure_yaw_matches_legacy_across_wrap_and_quaternion_sign() -> None:
    measured_yaw = np.deg2rad([170, 179, -179, -171])
    yaw = np.unwrap(measured_yaw)
    source = source_points(len(yaw))
    weights = np.ones(source.shape[:2])
    orientation = Rotation.from_euler("x", np.full((len(yaw), 1), 0.4))
    rotations = orientation.as_matrix()
    opposite_quat = orientation.as_quat()
    opposite_quat[::2] *= -1
    np.testing.assert_allclose(
        rotation_steps(measured_yaw, Rotation.from_quat(opposite_quat).as_matrix()),
        np.deg2rad([[0, 0, 9], [0, 0, 2], [0, 0, 8]]),
        atol=1e-12,
    )
    cfg = TemporalPlacementConfig()
    parameters = np.column_stack((yaw, np.zeros((len(yaw), 3)))).ravel()
    baseline = PlacementObjective(source, source, weights, 59.94, cfg).smooth_residual(
        parameters
    )
    final = PlacementObjective(
        source,
        source,
        weights,
        59.94,
        replace(cfg, orientation_mode="final_rotation"),
        source_rotations=rotations,
    ).smooth_residual(parameters)
    np.testing.assert_allclose(final[:, 2:], baseline, atol=1e-12)
    np.testing.assert_allclose(final[:, :2], 0, atol=1e-12)


@pytest.mark.parametrize("angle", [1e-8, np.pi - 3e-5, np.pi])
def test_so3_log_and_jacobian_remain_finite_near_zero_and_pi(angle: float) -> None:
    axis = np.array([2, 3, 4]) / np.sqrt(29)
    rotations = Rotation.from_rotvec(
        np.stack([np.zeros(3), angle * axis, angle * axis])
    ).as_matrix()
    source = source_points(3)
    objective = PlacementObjective(
        source,
        source,
        np.ones(source.shape[:2]),
        30.0,
        TemporalPlacementConfig(orientation_mode="final_rotation"),
        source_rotations=rotations,
    )
    parameters = np.zeros(12)
    rows = objective.smooth_residual(parameters)
    jacobian = objective.jacobian(parameters).toarray()
    assert np.isfinite(rows).all() and np.isfinite(jacobian).all()
    assert np.linalg.norm(rows[0, :3]) == pytest.approx(
        np.sqrt(0.1) * 30**2 * angle / 20
    )
    # A centered difference at the principal-log cut crosses branches.
    if angle < np.pi:
        numeric = approx_derivative(
            objective.residual, parameters, method="3-point", abs_step=1e-7
        )
        np.testing.assert_allclose(jacobian, numeric, atol=1e-6)
    fit = fit_temporal_placement(
        source,
        source,
        np.ones(source.shape[:2]),
        scale=1.0,
        fps=30.0,
        config=TemporalPlacementConfig(),
        source_rotations=rotations,
    )
    diagnostic = fit.diagnostics["attempts"][0]["final_rotation"]
    assert diagnostic["near_pi_steps"] == int(angle >= np.deg2rad(179))
    assert diagnostic["step_count"] == 2
    assert diagnostic["z_acceleration_rms_rad_s2"] == pytest.approx(
        angle * 30**2 * axis[2]
    )
    assert diagnostic["horizontal_acceleration_rms_rad_s2"] == pytest.approx(
        angle * 30**2 * np.linalg.norm(axis[:2])
    )


def test_final_rotation_fit_corrects_source_flip_and_preserves_fast_turn() -> None:
    count, flip_frame, fps = 17, 8, 30.0
    source = source_points(count)
    source[:, 9, 0] += 0.3 * np.sin(np.arange(count) * 0.5)
    yaw_gt = np.arange(count) * 0.26
    root_gt = np.tile([0, 0.5, 1.0], (count, 1))
    target = placed(source, yaw_gt, root_gt)
    source_yaw = yaw_gt.copy()
    source_yaw[flip_frame] += np.pi
    rotations = Rotation.from_euler("z", source_yaw[:, None])
    flipped_source = np.einsum("tij,tkj->tki", rotations.as_matrix(), source)
    cfg = TemporalPlacementConfig()
    common = dict(scale=1.0, fps=fps, source_rotations=rotations.as_matrix())
    correction = fit_temporal_placement(
        flipped_source,
        target,
        np.ones(source.shape[:2]),
        config=cfg,
        **common,
    )
    final = fit_temporal_placement(
        flipped_source,
        target,
        np.ones(source.shape[:2]),
        config=replace(cfg, orientation_mode="final_rotation"),
        **common,
    )
    expected = Rotation.from_euler("z", yaw_gt[:, None])
    correction_rotation = (
        Rotation.from_euler("z", correction.yaw_correction[:, None]) * rotations
    )
    final_rotation = Rotation.from_euler("z", final.yaw_correction[:, None]) * rotations
    assert (
        correction_rotation[flip_frame] * expected[flip_frame].inv()
    ).magnitude() > 1.0
    assert (final_rotation * expected.inv()).magnitude().max() < 1e-8
    actual_steps = rotation_steps(final.yaw_correction, rotations.as_matrix())
    np.testing.assert_allclose(actual_steps[:, 2] * fps, 7.8, atol=1e-8)
    expected_wrist_velocity = np.diff(target[:, 9], axis=0) * fps
    np.testing.assert_allclose(
        np.diff(final.joints[:, 9], axis=0) * fps, expected_wrist_velocity, atol=1e-8
    )


def test_temporal_fit_reduces_translation_noise_without_changing_articulation() -> None:
    source = source_points(45)
    rng = np.random.default_rng(3)
    root = np.column_stack(
        (np.linspace(0, 2, len(source)), np.zeros(len(source)), np.ones(len(source)))
    )
    target = source + (root + rng.normal(0, 0.035, root.shape))[:, None]
    fit = fit_temporal_placement(
        source,
        target,
        np.ones(source.shape[:2]),
        scale=1.0,
        fps=30.0,
        config=TemporalPlacementConfig(),
    )
    assert (
        np.linalg.norm(fit.hip_position - root, axis=-1).mean()
        < np.linalg.norm(target[:, 11:13].mean(1) - root, axis=-1).mean() * 0.7
    )
    # Rigid per-frame placement preserves all pairwise distances.
    np.testing.assert_allclose(
        np.linalg.norm(fit.joints[:, :, None] - fit.joints[:, None], axis=-1),
        np.linalg.norm(source[:, :, None] - source[:, None], axis=-1),
        atol=1e-8,
    )


@pytest.mark.parametrize("window_final_rotation", [False, True])
def test_no_temporal_bridge_over_missing_data_or_body_segment_boundary(
    window_final_rotation: bool,
) -> None:
    source = source_points(12)
    root = np.zeros((12, 3))
    root[:, 2] = 1
    root[4:8, 0] = 10
    root[8:, 0] = -10
    target = placed(source, np.zeros(12), root, 1.1)
    weights = np.ones((12, 17))
    weights[3] = 0
    ids = np.r_[np.zeros(8, np.int64), np.ones(4, np.int64)]
    config = TemporalPlacementConfig()
    rotations = None
    if window_final_rotation:
        rotations = Rotation.from_euler(
            "z", np.repeat([0.0, 1.0, 2.3], 4)[:, None]
        ).as_matrix()
        rotations[3] = (
            0  # Unavailable rotations outside support never enter the objective.
        )
        config = replace(
            config,
            orientation_mode="final_rotation",
            solver_method="window_then_whole",
            window_seconds=3 / 60,
            window_overlap_seconds=1 / 60,
        )
    result = fit_supported_track(
        source,
        target,
        weights,
        ids,
        fps=60.0,
        config=config,
        source_rotations=rotations,
    )
    assert (
        not result.valid[3]
        and result.reasons[3] == PlacementRejection.INSUFFICIENT_JOINTS
    )
    np.testing.assert_array_equal(result.hip_position[3], 0)
    np.testing.assert_allclose(
        result.hip_position[result.valid], root[result.valid], atol=1e-8
    )
    np.testing.assert_allclose(result.yaw_correction, 0, atol=1e-8)
    assert result.scale == pytest.approx(1.1) and len(result.intervals) == 3


def test_final_rotation_mode_requires_source_rotations() -> None:
    source = source_points(3)
    with pytest.raises(ValueError, match="requires source body-to-court rotations"):
        fit_temporal_placement(
            source,
            source,
            np.ones(source.shape[:2]),
            scale=1.0,
            fps=30.0,
            config=TemporalPlacementConfig(orientation_mode="final_rotation"),
        )


def test_solver_failure_is_recorded_without_fallback() -> None:
    source = source_points(5)
    target = source.copy()
    target[2, :, 0] += 0.3
    weights = np.ones((5, 17))
    weights[2, :2] = 0
    result = fit_supported_track(
        source,
        target,
        weights,
        np.zeros(5, np.int64),
        fps=30.0,
        config=TemporalPlacementConfig(max_nfev=1),
    )
    assert not result.valid.any()
    assert (result.reasons == PlacementRejection.SOLVER_FAILED).all()
    solver = result.intervals[0]["solver"]
    assert (solver["frame_count"], solver["variable_count"]) == (5, 20)
    assert (
        solver["joint_support_histogram"][15],
        solver["joint_support_histogram"][17],
    ) == (1, 4)
    assert (
        solver["normalization"]["weight_sum"],
        solver["normalization"]["position_denominator"],
    ) == (83, 9)
    assert solver["normalization"]["orientation_denominator"] == 3
    assert (
        solver["solver_settings"]["ftol"]
        == solver["solver_settings"]["xtol"]
        == solver["solver_settings"]["gtol"]
        == 1e-7
    )
    assert len(solver["attempts"]) == 1
    attempt = solver["attempts"][0]["final_solve"]
    assert (attempt["status"], attempt["nfev"], attempt["njev"]) == (0, 1, 1)
    assert not attempt["nonfinite"]
    assert attempt["initial_cost"] == pytest.approx(
        0.05 * (30**2 * 0.3 / 10) ** 2 * 6 / 9
    )
    assert attempt["initial_cost"] == attempt["final_cost"]
    assert attempt["optimality"] > 0
    json.dumps(solver, allow_nan=False)


def test_nonfinite_result_is_rejected_even_when_solver_reports_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = source_points(3)

    def nonfinite(fun, initial, **kwargs):
        result = least_squares(fun, initial, **kwargs)
        result.x[0] = np.nan
        result.cost = np.inf
        return result

    monkeypatch.setattr(
        "src.tennis_scene.motion_alignment.temporal_solver.least_squares", nonfinite
    )
    with pytest.raises(PlacementUnavailable) as failure:
        fit_temporal_placement(
            source,
            source,
            np.ones((3, 17)),
            scale=1.0,
            fps=30.0,
            config=TemporalPlacementConfig(),
        )
    diagnostics = failure.value.diagnostics
    assert diagnostics is not None
    final = diagnostics["attempts"][0]["final_solve"]
    assert final["status"] > 0 and final["nonfinite"] and not final["success"]
    assert final["final_cost"] is None
    json.dumps(diagnostics, allow_nan=False)


@pytest.mark.parametrize("mode", ["correction_yaw", "final_rotation"])
def test_window_retains_full_loss_and_gradient_for_every_updated_frame(
    mode: Literal["correction_yaw", "final_rotation"],
) -> None:
    rng = np.random.default_rng(219)
    source = source_points(9)
    target = source + rng.normal(size=source.shape) * 0.1
    weights = rng.uniform(0.1, 1.0, size=source.shape[:2])
    weights[2:4, :2] = 0
    cfg = TemporalPlacementConfig(orientation_mode=mode)
    full = PlacementObjective(
        source,
        target,
        weights,
        30.0,
        cfg,
        source_rotations=Rotation.from_rotvec(
            rng.normal(size=(9, 3)) * 0.1
        ).as_matrix(),
    )
    parameters = rng.normal(size=36) * 0.1
    for start, stop in [(0, 2), (3, 5), (7, 9)]:
        active = slice(4 * start, 4 * stop)
        window = WindowObjective(full, source, target, weights, parameters, start, stop)
        changed = parameters.copy()
        changed[active] += rng.normal(size=8) * 0.04
        local_before, local_after = (
            window.residual(parameters[active]),
            window.residual(changed[active]),
        )
        full_before, full_after = full.residual(parameters), full.residual(changed)
        assert 0.5 * (
            np.dot(local_after, local_after) - np.dot(local_before, local_before)
        ) == pytest.approx(
            0.5 * (np.dot(full_after, full_after) - np.dot(full_before, full_before)),
            abs=1e-11,
        )
        np.testing.assert_allclose(
            window.jacobian(changed[active]).T @ local_after,
            (full.jacobian(changed).T @ full_after)[active],
            atol=1e-10,
        )


@pytest.mark.parametrize("whole_failures", [0, 1, 2])
def test_whole_then_window_retries_only_failure_and_requires_final_convergence(
    monkeypatch: pytest.MonkeyPatch,
    whole_failures: int,
) -> None:
    source = source_points(7)
    target = source.copy()
    target[3, :, 2] += 0.05
    whole_initials: list[np.ndarray] = []
    window_initials: list[np.ndarray] = []

    def solve(fun, initial, **kwargs):
        fit = least_squares(fun, initial, **kwargs)
        if len(initial) == 28:
            whole_initials.append(initial.copy())
            if len(whole_initials) <= whole_failures:
                return SimpleNamespace(
                    **{**fit, "success": False, "status": 0, "x": fit.x + 50}
                )
        else:
            window_initials.append(initial.copy())
        return fit

    monkeypatch.setattr(
        "src.tennis_scene.motion_alignment.temporal_solver.least_squares", solve
    )
    result = fit_supported_track(
        source,
        target,
        np.ones(source.shape[:2]),
        np.zeros(7, np.int64),
        fps=10.0,
        config=TemporalPlacementConfig(
            solver_method="whole_then_window",
            window_seconds=0.4,
            window_overlap_seconds=0.1,
        ),
    )
    interval = result.intervals[0]
    attempts = interval["solver"]["attempts"]
    assert attempts[0]["method"] == "whole"
    assert attempts[0]["final_solve"]["success"] == (whole_failures == 0)
    assert (len(whole_initials), len(attempts)) == (
        (1, 1) if whole_failures == 0 else (2, 2)
    )
    assert result.valid.all() == (whole_failures < 2)
    if whole_failures:
        np.testing.assert_array_equal(window_initials[0], whole_initials[0][:16])
        retry = attempts[1]
        assert retry["method"] == "window_then_whole"
        expected_windows = [("forward", 0, 4), ("forward", 3, 7), ("backward", 0, 4)]
        assert [
            (w["direction"], w["start_frame"], w["end_frame"]) for w in retry["windows"]
        ] == expected_windows
        assert all(w["success"] for w in retry["windows"])
        assert retry["boundary"]["frames"] == [3, 4]
        assert retry["boundary"]["triplets"] == 3
        assert (
            retry["boundary"]["warmed"]["position_cost"]
            < retry["boundary"]["initial"]["position_cost"]
        )
        sums = [attempts[0]["final_solve"], *retry["windows"], retry["final_solve"]]
        assert interval["solver"]["work"]["frame_evaluations"] == sum(
            s["frame_count"] * s["nfev"] for s in sums
        )


@pytest.mark.parametrize("method", ["window_then_whole", "whole_then_window"])
def test_residual_work_includes_boundary_diagnostics_and_retries(
    monkeypatch: pytest.MonkeyPatch,
    method: Literal["window_then_whole", "whole_then_window"],
) -> None:
    source = source_points(7)
    target = source.copy()
    target[3, :, 2] += 0.05
    objective_calls: list[int] = []
    boundary_calls: list[int] = []
    inside_objective = False
    original_residual, original_smooth = (
        PlacementObjective.residual,
        PlacementObjective.smooth_residual,
    )

    def residual(objective: PlacementObjective, parameters: np.ndarray) -> np.ndarray:
        nonlocal inside_objective
        inside_objective = True
        try:
            result = original_residual(objective, parameters)
        finally:
            inside_objective = False
        assert isinstance(result, np.ndarray)
        objective_calls.append(result.size)
        return result

    def smooth(objective: PlacementObjective, parameters: np.ndarray) -> np.ndarray:
        result = original_smooth(objective, parameters)
        assert isinstance(result, np.ndarray)
        if not inside_objective:
            boundary_calls.append(result.size)
        return result

    monkeypatch.setattr(PlacementObjective, "residual", residual)
    monkeypatch.setattr(PlacementObjective, "smooth_residual", smooth)
    track = fit_supported_track(
        source,
        target,
        np.ones(source.shape[:2]),
        np.zeros(7, np.int64),
        fps=10.0,
        config=TemporalPlacementConfig(
            solver_method=method,
            max_nfev=1,
            window_seconds=0.4,
            window_overlap_seconds=0.1,
        ),
    )
    solver = track.intervals[0]["solver"]
    if method == "whole_then_window":
        assert len(solver["attempts"]) == 2
        assert solver["attempts"][0]["final_solve"]["status"] == 0
    assert boundary_calls == [
        20,
        20,
        20,
    ]  # Three evaluations of five four-component triplets.
    assert solver["attempts"][-1]["boundary"]["residual_values"] == sum(boundary_calls)
    work = solver["work"]
    assert work["residual_values"] == sum(objective_calls) + sum(boundary_calls)
    extra_initial_cost = 3 * 7 * 17 + 20 if method == "window_then_whole" else 0
    assert (
        work["diagnostic_residual_values"] == sum(boundary_calls) + extra_initial_cost
    )


def test_scale_failure_and_zero_joint_support_are_explicit() -> None:
    source = source_points(5)
    cfg = TemporalPlacementConfig()
    with pytest.raises(PlacementUnavailable, match="outside configured bounds"):
        estimate_body_scale(source, 3 * source, np.ones((5, 17)), cfg)
    result = fit_supported_track(
        source, source, np.zeros((5, 17)), np.zeros(5, np.int64), fps=30.0, config=cfg
    )
    assert result.scale is None and not result.valid.any()
    with pytest.raises(ValueError, match="positive"):
        replace(cfg, temporal_weight=float("nan"))


def test_single_supported_frame_has_no_acceleration_term() -> None:
    source = source_points(1)
    expected = source + [1, 2, 3]
    result = fit_temporal_placement(
        source,
        expected,
        np.ones((1, 17)),
        scale=1.0,
        fps=30.0,
        config=TemporalPlacementConfig(),
    )
    np.testing.assert_allclose(result.joints, expected, atol=1e-7)
