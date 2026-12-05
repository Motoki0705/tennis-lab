"""Exercise the pinned fork's AMP attempt with an actual CPU GradScaler."""

import importlib.util
import os
from pathlib import Path

import pytest
import torch


def test_overflow_preserves_adam_and_advances_the_cosine_schedule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = os.environ.get("I2710_LETITSNOW_AMP_SOURCE")
    if source is None:
        pytest.skip(
            "Set I2710_LETITSNOW_AMP_SOURCE to the pinned rain continuation fork"
        )
    monkeypatch.syspath_prepend(source)
    spec = importlib.util.spec_from_file_location(
        "w2_amp_weather_state", Path(source) / "weather_state.py"
    )
    assert spec is not None and spec.loader is not None
    state = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(state)

    weight = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    optimizer = torch.optim.Adam([weight], lr=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1000)
    scaler = torch.amp.GradScaler("cpu", init_scale=128.0)
    for step in (1, 2):
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(weight.square().sum()).backward()
        scaler.unscale_(optimizer)
        assert state.amp_step(scaler, optimizer, scheduler) == (128.0, 128.0, False)
        assert scheduler.last_epoch == step

    saved = weight.detach().clone()
    adam_moments = optimizer.state[weight]["exp_avg"].clone()
    optimizer.zero_grad(set_to_none=True)
    overflow = weight * torch.tensor([float("inf"), -1.0])
    scaler.scale(overflow.sum()).backward()
    scaler.unscale_(optimizer)
    assert state.amp_step(scaler, optimizer, scheduler) == (128.0, 64.0, True)
    assert torch.equal(weight.detach(), saved)
    assert torch.equal(optimizer.state[weight]["exp_avg"], adam_moments)
    assert optimizer.state[weight]["step"].item() == 2
    assert scheduler.last_epoch == 3

    optimizer.zero_grad(set_to_none=True)
    scaler.scale(weight.square().sum()).backward()
    scaler.unscale_(optimizer)
    assert state.amp_step(scaler, optimizer, scheduler) == (64.0, 64.0, False)
    assert optimizer.state[weight]["step"].item() == 3
    assert scheduler.last_epoch == 4
    assert torch.all(weight.detach() < saved)
