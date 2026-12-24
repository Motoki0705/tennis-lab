"""RoPE architecture, trajectory-only GAN and zero-noise experiment contracts."""

from dataclasses import asdict
from typing import Any

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from src.tasks.ball_refiner_3d.configuration.core import parse_section
from src.tasks.ball_refiner_3d.configuration.data import CorruptionConfig
from src.tasks.ball_refiner_3d.configuration.model import ModelConfig
from src.tasks.ball_refiner_3d.configuration.training import training_config
from src.tasks.ball_refiner_3d.data.augmentation.noise import coordinate_noise
from src.tasks.ball_refiner_3d.model_io.factory import build_refiner
from src.tasks.ball_refiner_3d.visualization.dataset_review.contracts import (
    Augmentation,
)
from tests.support.tasks.ball_refiner_3d.coordinate_rope_gan_fixtures import (
    configuration,
)


def test_zero_noise_is_exact_and_mixed_invalid_configuration_is_rejected():
    config = CorruptionConfig(0.5, 0.0, 3, 10, 0.0, 0.0, 0.0, 3)
    noise = coordinate_noise((4, 500), config, np.random.default_rng(4))
    assert noise.shape == (4, 500, 2) and np.count_nonzero(noise) == 0
    assert Augmentation(**asdict(config)).config() == config
    for change in (
        {"jitter_sigma_px": 3.0},
        {"outlier_probability": 0.1},
        {"noise_p95_px": -1.0},
    ):
        with pytest.raises(ValueError):
            CorruptionConfig(**(asdict(config) | change))


def test_schedule_must_reach_target_and_defaults_have_only_event_corruption():
    config = configuration()
    raw: Any = OmegaConf.to_container(config, resolve=True)
    corruption = parse_section(CorruptionConfig, raw["augmentation"])
    assert (
        corruption.noise_p95_px
        == corruption.jitter_sigma_px
        == corruption.outlier_probability
        == corruption.isolated_probability
        == 0
    )
    config.training.gan.enabled = True
    config.training.gan.schedule_enabled = True
    config.training.gan.warmup_steps = config.training.steps
    with pytest.raises(ValueError, match="must finish within"):
        training_config(config)


@pytest.mark.parametrize("architecture", ["regression", "flow"])
def test_forward_can_compile_without_moving_validation_into_tensor_graph(architecture):
    from src.tasks.ball_refiner_3d.model_io.factory import bind_refiner

    torch.set_num_threads(1)
    model = build_refiner(
        ModelConfig(3, architecture, 16, 1, 2, 0.0, 3, 64, 8, 10000.0, "swiglu", False)
    ).eval()
    binding = bind_refiner(model)
    batch = {
        "coordinates": torch.randn(2, 16, 3),
        "missing": torch.zeros(2, 16, dtype=torch.bool),
        "padding": torch.zeros(2, 16, dtype=torch.bool),
    }
    if architecture == "flow":
        batch.update(state=torch.randn(2, 16, 3), time=torch.full((2,), 0.5))
    with torch.no_grad():
        before = binding.run(batch)
        model.compile(backend="eager", fullgraph=True)
        after = binding.run(batch)
    torch.testing.assert_close(after, before, atol=0, rtol=0)
    batch["coordinates"][0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        binding.run(batch)


@pytest.mark.parametrize(
    "override",
    [
        "training.steps_per_epoch=10",
        "training.gan.warmup_epochs=3",
        "training.gan.generator_gradient_clip_val=0.5",
        "run.gpus=2",
    ],
)
def test_unused_derived_training_overrides_are_rejected(override):
    with pytest.raises(ValueError):
        training_config(configuration([override]))


@pytest.mark.parametrize(
    "overrides,message",
    [
        (["model.physics_heads=true"], "Physics heads require"),
        (["loss.physics.field_weight=1.0"], "Physics heads require"),
        (
            [
                "model.physics_heads=true",
                "loss.physics.segment_weight=1.0",
                "loss.physics.reconstruction_weight=1.0",
            ],
            "Integrated objectives require",
        ),
        (
            [
                "model.physics_heads=true",
                "loss.physics.field_weight=1.0",
                "loss.physics.segment_weight=1.0",
                "training.gan.enabled=true",
            ],
            "not combined with GAN",
        ),
        (["loss.physics.consistency_gradient=sideways"], "consistency_gradient"),
        (["data.window.length=2048"], "length <= max_length"),
    ],
)
def test_physics_and_window_settings_are_validated(overrides, message):
    with pytest.raises(ValueError, match=message):
        training_config(configuration(overrides))


def test_full_physics_configuration_is_accepted(tmp_path):
    settings = training_config(
        configuration(
            [
                f"paths.data_root={tmp_path}",
                "model.physics_heads=true",
                "loss.physics.field_weight=1.0",
                "loss.physics.segment_weight=1.0",
                "loss.physics.reconstruction_weight=1.0",
                "loss.physics.consistency_weight=1.0",
            ]
        )
    )
    assert settings.physics.integrates and settings.model.physics_heads
    assert settings.window.length == 128 and settings.window.max_length == 1024
