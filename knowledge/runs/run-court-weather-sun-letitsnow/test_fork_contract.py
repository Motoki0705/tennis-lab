"""CPU checks for the pinned external weather runtime, with no CUDA imports."""

import importlib
import os
import pickle
import random
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def vendor(monkeypatch: pytest.MonkeyPatch) -> Path:
    raw = os.environ.get("I2710_LETITSNOW_SOURCE")
    if raw is None:
        pytest.skip("Set I2710_LETITSNOW_SOURCE to the pinned vendor checkout")
    source = Path(raw).resolve(strict=True)
    monkeypatch.syspath_prepend(str(source))
    return source


def test_appearance_config_is_strict_and_normalizes_scalar_and_axis_scale(
    vendor: Path, tmp_path: Path
) -> None:
    weather = importlib.import_module("weather_io")
    path = vendor / "configs/rain.json"
    config, appearance = weather.fixed_config(path)
    assert appearance.scale == (0.002, 0.002, 0.002)
    assert "wet" not in config["optimization"]["prompt_template"].lower()
    changed = tmp_path / "appearance.json"
    config["appearance"]["scale"] = [0.004, 0.006, 0.008]
    weather.write_json(changed, config)
    assert weather.fixed_config(changed)[1].scale == (0.004, 0.006, 0.008)
    config["appearance"]["scale"] = [True, 0.006, 0.008]
    weather.write_json(changed, config)
    with pytest.raises(ValueError, match="numeric value for scale"):
        weather.fixed_config(changed)


def test_mpm_id_join_and_retirement_are_independent_of_active_row(
    vendor: Path, tmp_path: Path
) -> None:
    weather = importlib.import_module("weather_io")
    frames = [
        [(1, (1, 3, 0), False), (3, (2, 6, 0), False), (8, (7, 8, 1), False)],
        [
            (1, (1, 1, 0), True),
            (3, (1, 4, 2), False),
            (8, (8, 9, 1), False),
            (12, (5, 8, 3), False),
        ],
    ]
    entries = []
    for tick, data in enumerate(frames):
        path = tmp_path / f"{tick:06d}.npy"
        arr = np.array(data, dtype=weather.TRACK_DTYPE)
        np.save(path, arr, allow_pickle=False)
        entries.append({"sha256": weather.sha256(path), "active": 3, "retired": tick})
    weather.write_json(
        tmp_path / "manifest.json",
        {"schema": "fixed_weather_tracks_v1", "ticks": entries, "complete": True},
    )
    reader = weather.Tracks(tmp_path)
    state = reader.get_moving_data(1)
    np.testing.assert_array_equal(state["ids"], [3, 8, 12])
    np.testing.assert_array_equal(state["previous_row"], [1, 2, -1])
    np.testing.assert_array_equal(
        state["velocity"], [[-1, -2, 2], [1, 1, 0], [0, 0, 0]]
    )
    with pytest.raises(ValueError, match="Missing MPM tick"):
        reader.get_moving_data(2)


def test_raster_projection_uses_integer_pixel_centers(vendor: Path) -> None:
    module = importlib.import_module("weather_camera")
    K = np.array([[36.0, 0, 31], [0, 39.0, 20], [0, 0, 1.0]])
    matrix = module.projection_from_K(K, 63, 47, 0.01, 10.0)
    point = matrix @ [1 / 3, -8 / 39, 2, 1]
    u, v = ((point[:2] / point[3] + 1) * [63, 47] - 1) * 0.5
    np.testing.assert_allclose([u, v], [37.0, 16.0], atol=1e-6)


def test_vae_convolution_stripes_preserve_values_and_input_gradients(
    vendor: Path,
) -> None:
    module = importlib.import_module("weather_vae")
    rng = torch.Generator().manual_seed(19)
    conv = torch.nn.Conv3d(2, 3, (3, 3, 2), stride=(1, 2, 1), dilation=(1, 2, 1))
    conv.double().requires_grad_(False)
    inputs = torch.randn((1, 2, 5, 17, 7), generator=rng, dtype=torch.float64)
    inputs.requires_grad_(True)
    expected = conv(inputs)
    actual = module.StripedConv3d(conv, rows=2)(inputs)
    gradient = torch.randn(expected.shape, generator=rng, dtype=torch.float64)
    (expected_grad,) = torch.autograd.grad(expected, inputs, gradient)
    (actual_grad,) = torch.autograd.grad(actual, inputs, gradient)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-12, atol=1e-12)


def test_vae_conv_layout_reorders_frozen_weights_and_restores_the_output_layout(
    vendor: Path,
) -> None:
    module = importlib.import_module("weather_vae")
    layer = torch.nn.Conv3d(3, 4, 3).double().requires_grad_(False)
    weight = layer.weight.detach().clone()
    inputs = torch.randn(1, 3, 3, 8, 7, dtype=torch.float64)
    expected = layer(inputs)
    wrapped = module.LayoutConv3d(layer)
    wrapped.set_channels_last(True)
    assert layer.weight.is_contiguous(memory_format=torch.channels_last_3d)
    assert wrapped(inputs).is_contiguous()
    assert torch.equal(layer.weight, weight)
    torch.testing.assert_close(wrapped(inputs), expected, atol=1e-12, rtol=1e-12)
    wrapped.set_channels_last(False)
    assert layer.weight.is_contiguous()
    assert torch.equal(wrapped(inputs), expected)


def test_static_resume_loads_numpy_scalars_with_a_scoped_allowlist(
    vendor: Path, tmp_path: Path
) -> None:
    state = importlib.import_module("weather_state")
    path = tmp_path / "static.pth"
    plan = {
        "schema": "fixed_weather_static_fit_v1",
        "optimization": {"iterations": 30_000},
    }
    radius = np.float64(1.687435579299927)
    rate = np.float64(0.00012531811427711148)
    checkpoint = {
        "plan": plan,
        "iteration": 5000,
        "model": (
            torch.tensor([[1.0, 2.0, 3.0]]),
            {"param_groups": [{"lr": rate}]},
            radius,
        ),
    }
    torch.save(checkpoint, path)

    restored = state.read_static_checkpoint(path, plan, 10_000, map_location="cpu")
    torch.testing.assert_close(restored["model"][0], checkpoint["model"][0])
    assert type(restored["model"][1]["param_groups"][0]["lr"]) is np.float64
    assert restored["model"][1]["param_groups"][0]["lr"] == rate
    assert type(restored["model"][2]) is np.float64
    assert restored["model"][2] == radius
    with pytest.raises(ValueError, match="towards the original schedule"):
        state.read_static_checkpoint(path, plan, 5000, map_location="cpu")
    with pytest.raises(pickle.UnpicklingError):
        torch.load(path, map_location="cpu", weights_only=True)
    torch.save({**checkpoint, "unsupported": random.Random(1)}, path)
    with pytest.raises(pickle.UnpicklingError):
        state.read_static_checkpoint(path, plan, 10_000, map_location="cpu")


def test_sds_checkpoint_restores_next_update_at_fixed_schedule(
    vendor: Path, tmp_path: Path
) -> None:
    state = importlib.import_module("weather_state")
    assert (state.diffusion_upper_step(1), state.diffusion_upper_step(1000)) == (
        980,
        740,
    )
    path = tmp_path / "checkpoint.pth"
    plan = {"n": 1000, "effect": "fog"}

    def setup():
        model = torch.nn.Linear(2, 1)
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1000)
        scaler = torch.amp.GradScaler("cpu", init_scale=64, growth_interval=1)
        return model, opt, sched, scaler

    def step(model, opt, sched, scaler):
        opt.zero_grad()
        rng = [random.random(), np.random.random()]
        loss = (
            model(torch.randn(2, 2) * torch.tensor(rng, dtype=torch.float32))
            .square()
            .sum()
        )
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        return loss.detach()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    run = setup()
    step(*run)
    state.save_checkpoint(path, *run, plan, 1)
    target_loss = step(*run)
    restored = setup()
    assert state.read_checkpoint(path, plan, *restored) == 2
    assert restored[-1].get_scale() == 128
    assert torch.equal(step(*restored), target_loss)
    for ref, actual in zip(run[0].parameters(), restored[0].parameters(), strict=True):
        assert torch.equal(ref, actual)
    assert restored[2].get_last_lr() == run[2].get_last_lr()
    with pytest.raises(ValueError, match="different frozen run"):
        state.read_checkpoint(path, {**plan, "n": 2}, *restored)
