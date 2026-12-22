"""Numerical contracts shared by E003 through E005."""

import math

import pytest
import torch

from src.tasks.mono_scene_fm.configuration.experiments import experiments
from src.tasks.mono_scene_fm.configuration.flow import FlowConfig
from src.tasks.mono_scene_fm.models.process import Process, ddim_coefficients
from src.tasks.mono_scene_fm.models.state import Scene, noise
from src.tasks.mono_scene_fm.models.transformer import Velocity
from src.tasks.mono_scene_fm.training.objective import masked_mse, projected_huber
from src.tasks.mono_scene_fm.training.runner import optimizer_for


def test_matrix_uses_fixed_recipes_and_seed_replicates() -> None:
    configs = experiments()
    assert len(configs) == 38
    for base, observed, feedback in (
        ("e003c", "e009i", "e009k"),
        ("e003d", "e009j", "e009l"),
    ):
        assert configs[observed] == configs[base].model_copy(update={"skeleton": True})
        assert configs[feedback].feedback_limit is not None
        assert (
            configs[feedback].model_copy(update={"feedback_limit": None})
            == configs[observed]
        )
        assert configs["e009m-" + configs[base].method] == configs[observed].model_copy(
            update={"visual": False, "features": ()}
        )

    assert [configs["e003" + c].method for c in "abcdef"] == [
        "fm",
        "fm",
        "fm",
        "diffusion",
        "regression",
        "fm",
    ]
    for name, cfg in configs.items():
        sizes = {"s": (256, 4, 4), "l": (512, 8, 8), "xl": (768, 12, 12)}
        size = sizes[name.split("-")[1]] if name.startswith("e008") else (384, 6, 6)
        assert (cfg.width, cfg.heads, cfg.layers, cfg.steps) == (*size, 16)
        assert cfg.temporal_weight == (0.5 if name.startswith("e007") else 0)
        assert not cfg.pack_2x2
        assert (cfg.updates, cfg.warmup_updates, cfg.schedule, cfg.learning_rate) == (
            30000,
            1000,
            "cosine",
            0.0002,
        )
        assert (
            cfg.dropout,
            cfg.static_weight,
            cfg.weight_decay,
            cfg.exclude_from_decay,
        ) == (0.1, 0.1, 0.05, True)
        assert cfg.ema_decay == 0.999 and cfg.seed == (
            43 if name.endswith("-43") else 42
        )
        if not name.startswith("e003"):
            assert (cfg.tau, cfg.loss, cfg.projection_weight) == (
                "zero_mix",
                "split",
                0.5,
            )
        assert FlowConfig.model_validate_json(cfg.model_dump_json()) == cfg
    for seed in (42, 43):
        for method in ("fm", "diffusion"):
            assert sorted(
                c.feature_dims
                for key, c in configs.items()
                if key.startswith(("e003", "e004"))
                and c.seed == seed
                and c.method == method
                and c.projection_weight
            ) == [(2048,), (2560,), (5120,)]
    for method in ("fm", "diffusion"):
        for source in ("dinov3", "vjepa", "da3", "concat"):
            assert configs[f"e005-{source}-{method}"].method == method
        for label in ("s", "l", "xl"):
            assert configs[f"e008-{label}-{method}"].method == method
    assert configs["e007g"].method == "fm" and configs["e007h"].method == "diffusion"
    for field in ("method", "tau", "loss"):
        with pytest.raises(ValueError):
            FlowConfig.model_validate(
                dict(configs["e003c"].model_dump(), **{field: "unknown"})
            )


@pytest.mark.parametrize("name", ["e003c", "e003d", "e003e"])
def test_endpoints_exact_reconstruction_and_oracle_sampler(name) -> None:
    process = Process(experiments()[name])
    eps = noise(2, torch.Generator().manual_seed(1))
    x = noise(2, torch.Generator().manual_seed(2))
    for value in (0.0, 0.25, 1.0):
        s = torch.tensor(value)
        state, target = process.training_pair(x, eps, s)
        if name == "e003c":
            torch.testing.assert_close(
                state.ball, (1 - value) * eps.ball + value * x.ball
            )
            torch.testing.assert_close(target.ball, x.ball - eps.ball)
        elif name == "e003d":
            torch.testing.assert_close(
                state.ball,
                math.sin(math.pi * value / 2) * x.ball
                + math.cos(math.pi * value / 2) * eps.ball,
            )
            torch.testing.assert_close(target, x)
        else:
            assert all(torch.count_nonzero(z) == 0 for z in state)
        torch.testing.assert_close(process.estimate(state, target, s), x)
    calls = []

    def oracle(state, s):
        calls.append(s.item())
        if name == "e003c":
            return Scene(*((b - a) / (1 - s) for a, b in zip(state, x, strict=True)))
        if name == "e003e":
            assert all(torch.count_nonzero(z) == 0 for z in state)
        return x

    sample = process.sample(2, torch.Generator().manual_seed(37), oracle)
    torch.testing.assert_close(sample, x)
    assert calls == ([0.0] if name == "e003e" else [i / 16 for i in range(16)])


def test_ddim_retains_each_noise_component() -> None:
    for k in range(16):
        a, b = ddim_coefficients(k, 16)
        assert a * math.cos(k * math.pi / 32) == pytest.approx(
            math.cos((k + 1) * math.pi / 32)
        )
        assert a * math.sin(k * math.pi / 32) + b == pytest.approx(
            math.sin((k + 1) * math.pi / 32)
        )
    assert ddim_coefficients(15, 16) == (0.0, 1.0)


def test_zero_mixture() -> None:
    t = Process(experiments()["e003c"]).time(
        torch.Generator().manual_seed(42), (100000,)
    )
    positive = t[t > 0]
    assert len(positive) / len(t) == pytest.approx(0.75, abs=0.005)
    assert float(positive.mean()) == pytest.approx(0.5, abs=0.005)
    assert positive.max() < 1 and t.min() == 0


def test_split_loss_has_one_vote_per_component() -> None:
    y = noise(2, torch.Generator())
    y.ball.fill_(1.0)
    y.players[..., :3] = 2
    y.players[..., 3:9] = 3
    y.players[..., 9:] = 4
    y.static.fill_(5.0)
    y.players[:, 1] = 100
    y.static[1] = 100
    w = Scene(
        torch.ones(2), torch.tensor([[1, 0, 1, 1]] * 2), torch.tensor([1, 0, 1, 1])
    )
    actual = masked_mse(
        y, Scene(*(torch.zeros_like(a) for a in y)), w, loss="split", static_weight=0.1
    )
    assert {k: v.item() for k, v in actual.items()} == dict(
        ball=1, pelvis=4, root=9, body=16, static=2.5, total=32.5
    )


def test_projection_mask_camera_and_depth_boundary() -> None:
    K = torch.diag(torch.tensor([32.0, 32.0, 1.0]))
    R = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    t = torch.tensor([0.0, 0.0, 0.1])
    truth = torch.zeros(5, 3)
    pred = torch.tensor(
        [
            [0.05, -0.2, 0.0],
            [0.0, 0.0, -0.1],
            [10.0, 20.0, -2.0],
            [40.0, 10.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        requires_grad=True,
    )
    weight = torch.tensor([1.0, 1.0, 1.0, 0.0, 1.0])
    value, excluded = projected_huber(pred, truth, weight, K, R, t)
    # One kept point has residuals 2 and .5, the other has two zeros.
    assert value.item() == pytest.approx((1.5 + 0.125) / 4)
    assert excluded.item() == 0.5
    value.backward()
    assert pred.grad.isfinite().all() and pred.grad[0].abs().sum() > 0
    assert pred.grad[1:].count_nonzero() == 0
    assert (
        projected_huber(pred, truth, torch.zeros_like(weight), K, R, t)[0].item() == 0
    )


def test_dropout_only_in_training_and_adamw_exclusions() -> None:
    cfg = experiments()["e003c"].model_copy(update=dict(width=16, heads=2, layers=1))
    model = Velocity(cfg)
    cond = model.condition(torch.zeros(1, 14, 24, 2048), 2)
    inputs = (noise(2, torch.Generator()), torch.tensor(0.2), cond)
    assert not torch.equal(model(*inputs).players, model(*inputs).players)
    model.eval()
    torch.testing.assert_close(model(*inputs), model(*inputs), atol=0, rtol=0)
    decay = {
        id(p): g["weight_decay"]
        for g in optimizer_for(model).param_groups
        for p in g["params"]
    }
    for key, p in model.named_parameters():
        exempt = key == "object_id" or key.startswith("norm.") or key.endswith(".bias")
        assert decay[id(p)] == (0 if exempt else 0.05)


@pytest.mark.parametrize("name", ["e004-27b-fm", "e004-4b-fm", "e003c"])
def test_full_width_feature_projection_and_shape_rejection(name) -> None:
    cfg = experiments()[name].model_copy(update=dict(width=16, heads=2, layers=1))
    model = Velocity(cfg)
    grids = tuple(torch.randn(1, 14, 24, d) for d in cfg.feature_dims)
    expected = model.visual(torch.cat(grids, -1).flatten(1, 2)) + model.grid
    torch.testing.assert_close(model.condition(grids, 2).visual, expected)
    with pytest.raises(ValueError, match="grids"):
        model.condition((*grids[:-1], grids[-1][:, :, :23]), 2)
