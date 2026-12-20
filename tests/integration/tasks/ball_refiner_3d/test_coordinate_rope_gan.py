from dataclasses import replace

import pytest
import torch

from src.tasks.ball_refiner_3d.configuration.core import parse_section
from src.tasks.ball_refiner_3d.configuration.model import ModelConfig
from src.tasks.ball_refiner_3d.configuration.training import parse_gan, training_config
from src.tasks.ball_refiner_3d.model_io.checkpoint import (
    checkpoint_metadata,
    load_checkpoint,
)
from src.tasks.ball_refiner_3d.model_io.factory import build_refiner
from src.tasks.ball_refiner_3d.models.discriminators import (
    build_refiner_discriminator,
)
from src.tasks.ball_refiner_3d.physics.targets import FlightClock
from src.tasks.base.training.gan_loss import LSGANLoss
from src.utils.models.components import TransformerBlock, default_ffn_dim
from tests.support.tasks.ball_refiner_3d.coordinate_rope_gan_fixtures import (
    configuration,
)


@pytest.mark.parametrize("dimensions", [3])
def test_requested_architecture_scores_only_complete_output_and_backpropagates(
    dimensions,
    tmp_path,
):
    torch.set_num_threads(1)
    config = configuration([f"paths.data_root={tmp_path}"])
    config.model.dimensions = dimensions
    raw = training_config(config).raw
    generator = build_refiner(parse_section(ModelConfig, raw["model"])).eval()
    _, disc_config = parse_gan(raw["training"]["gan"])
    discriminator = build_refiner_discriminator(dimensions, disc_config).eval()
    assert len(generator.blocks) == 8 and len(discriminator.network.blocks) == 4
    assert generator.config.width == discriminator.network.hidden_dim == 256
    assert (
        generator.config.ffn_dim == disc_config.ffn_dim == default_ffn_dim(256) == 704
    )
    assert all(isinstance(block, TransformerBlock) for block in generator.blocks)
    coords = torch.randn(2, 128, dimensions)
    missing = torch.zeros(2, 128, dtype=torch.bool)
    missing[:, 48:65] = True
    coords[missing] = float("nan")
    output = generator(coords, missing, torch.zeros_like(missing)).coordinates
    output.retain_grad()
    received = []
    discriminator.network.input_projection.register_forward_pre_hook(
        lambda _, args: received.append(args[0].detach().clone())
    )
    score = discriminator(output)
    assert score.shape == (2,)
    torch.testing.assert_close(received[0], output.detach())
    LSGANLoss().generator_loss(score).backward()
    assert torch.isfinite(output).all() and output.shape == coords.shape
    assert (
        output.grad[missing].abs().sum() > 0 and output.grad[~missing].abs().sum() > 0
    )
    assert generator.input.weight.grad.abs().sum() > 0
    # Neither an observed-input sequence nor a missing mask is part of D's API.
    with pytest.raises(TypeError):
        discriminator(output, coords, missing)


@pytest.mark.parametrize("ffn_type", ["swiglu", "mlp"])
def test_event_checkpoint_configured_ffn_roundtrips_with_checkpoint(tmp_path, ffn_type):
    config = ModelConfig(
        3, "regression", 16, 1, 2, 0.0, 3, 64, 8, 10000.0, ffn_type, False
    )
    model = build_refiner(config).eval()
    path = tmp_path / "v3.ckpt"
    metadata = checkpoint_metadata(
        model, event_sigma_frames=2.0, clock=FlightClock(9.8, 1 / 240, 4)
    )
    assert metadata["schema"] == "ball_refiner_3d.events.v3"
    assert metadata["event_classes"] == ["shot", "bounce", "net"]
    torch.save({**metadata, "model": model.state_dict()}, path)
    loaded, _ = load_checkpoint(path, torch.device("cpu"))
    assert loaded.config == config
    coords, missing = torch.randn(1, 16, 3), torch.zeros(1, 16, dtype=torch.bool)
    torch.testing.assert_close(
        model(coords, missing, missing),
        loaded(coords, missing, missing),
        atol=0,
        rtol=0,
    )
    with pytest.raises(ValueError, match="Unsupported FFN"):
        replace(config, ffn_type="invalid")
