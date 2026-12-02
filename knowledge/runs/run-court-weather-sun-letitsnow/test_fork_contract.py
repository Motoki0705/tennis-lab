"""CPU checks for the pinned external weather runtime, with no CUDA imports."""

import importlib
import os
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
