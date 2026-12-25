"""Shape and positional contracts for the court Transformer trunk."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from src.tasks.court_detection.configuration import CourtTransformerEncoderConfig
from src.tasks.court_detection.models.dinov3_dpt import (
    CourtTransformerEncoder,
    build_patch_positions,
)
from src.utils.configuration import SemanticConfigurationError
from src.utils.models.components.ffn_layers import DeepSeekV4SwiGLU

CONFIG = CourtTransformerEncoderConfig(
    name="transformer",
    enabled=True,
    dim=16,
    depth=1,
    num_heads=4,
    head_dim=4,
    ffn_dim=32,
    rope_dim=4,
    rope_theta=10000.0,
    dropout=0.0,
    attention_type="mha",
    n_kv_heads=None,
    ffn_type="swiglu",
)


def test_depth_and_non_square_grid_preserve_spatial_shape_and_return_query() -> None:
    encoder = CourtTransformerEncoder(
        replace(
            CONFIG,
            dim=32,
            depth=2,
            head_dim=8,
            rope_dim=8,
            ffn_dim=64,
            ffn_type="deepseek_v4_swiglu",
        )
    )
    features = torch.randn(2, 32, 2, 3, requires_grad=True)

    output = encoder(features)
    loss = output.spatial.square().mean() + output.pose_query.square().mean()
    loss.backward()

    assert output.spatial.shape == features.shape
    assert output.pose_query.shape == (2, 32)
    assert all(isinstance(block.ffn, DeepSeekV4SwiGLU) for block in encoder.blocks)
    assert encoder.pose_query.grad is not None
    assert features.grad is not None


@pytest.mark.parametrize("depth", [1, 8])
def test_depth_presets_build_the_requested_number_of_blocks(depth: int) -> None:
    encoder = CourtTransformerEncoder(replace(CONFIG, depth=depth))

    output = encoder(torch.zeros(1, 16, 2, 2))

    assert len(encoder.blocks) == depth
    assert output.pose_query.shape == (1, 16)


def test_patch_positions_use_zero_query_then_row_major_y_x_coordinates() -> None:
    positions = build_patch_positions((2, 3), device=torch.device("cpu"))

    assert positions.tolist() == [
        [0, 0],
        [0, 0],
        [0, 1],
        [0, 2],
        [1, 0],
        [1, 1],
        [1, 2],
    ]


def test_query_rope_frequency_is_identity_while_patch_frequency_is_not() -> None:
    encoder = CourtTransformerEncoder(CONFIG)
    frequencies = encoder.frequency_computer(
        build_patch_positions((2, 3), device=torch.device("cpu"))
    )

    torch.testing.assert_close(frequencies[0], torch.ones_like(frequencies[0]))
    assert not torch.equal(frequencies[2], frequencies[0])


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"dim": 18}, "head_dim"),
        ({"head_dim": 8}, "head_dim"),
        ({"rope_dim": 6, "dim": 32, "head_dim": 8}, "divisible by 4"),
        ({"rope_dim": 8}, "no larger than the attention head"),
        ({"depth": 0}, "depth"),
        ({"ffn_dim": 0}, "ffn_dim"),
        ({"rope_theta": 0.0}, "rope_theta"),
        ({"dropout": 1.0}, "dropout"),
        ({"ffn_type": "unknown"}, "ffn_type"),
        ({"enabled": False}, "enabled=true"),
    ],
)
def test_invalid_settings_fail_before_the_model_is_built(
    changes: dict[str, object], message: str
) -> None:
    with pytest.raises(SemanticConfigurationError, match=message):
        replace(CONFIG, **changes)  # type: ignore[arg-type]


def test_input_channel_shape_dtype_and_device_are_strict() -> None:
    encoder = CourtTransformerEncoder(CONFIG)

    with pytest.raises(ValueError, match="shape"):
        encoder(torch.zeros(1, 16, 2))
    with pytest.raises(ValueError, match="channels"):
        encoder(torch.zeros(1, 8, 2, 2))
    with pytest.raises(TypeError, match="floating"):
        encoder(torch.zeros(1, 16, 2, 2, dtype=torch.int64))
    with pytest.raises(TypeError, match="dtype"):
        encoder(torch.zeros(1, 16, 2, 2, dtype=torch.float64))
    with pytest.raises(TypeError, match="dtype"):
        encoder(torch.zeros(1, 16, 2, 2, dtype=torch.bfloat16))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        for dtype in (torch.float64, torch.float16):
            with pytest.raises(TypeError, match="dtype"):
                encoder(torch.zeros(1, 16, 2, 2, dtype=dtype))


def test_padding_token_perturbation_cannot_reach_pose_query_or_gradients() -> None:
    torch.manual_seed(7)
    encoder = CourtTransformerEncoder(replace(CONFIG, depth=2)).eval()
    features = torch.randn(1, 16, 2, 3, requires_grad=True)
    patch_valid_mask = torch.tensor(
        [[[True, True, False], [True, True, False]]],
        dtype=torch.bool,
    )
    perturbed = features.detach().clone()
    perturbed[:, :, :, -1] += 10_000.0

    output = encoder(features, patch_valid_mask=patch_valid_mask)
    perturbed_output = encoder(
        perturbed,
        patch_valid_mask=patch_valid_mask,
    )

    torch.testing.assert_close(output.pose_query, perturbed_output.pose_query)
    torch.testing.assert_close(output.spatial, perturbed_output.spatial)
    (output.pose_query.square().sum() + output.spatial.square().sum()).backward()

    assert features.grad is not None
    invalid = ~patch_valid_mask.unsqueeze(1).expand_as(features)
    assert torch.count_nonzero(features.grad[invalid]).item() == 0
    assert torch.count_nonzero(features.grad[~invalid]).item() > 0


def test_patch_valid_mask_is_strict_and_rejects_all_invalid_samples() -> None:
    encoder = CourtTransformerEncoder(CONFIG)
    features = torch.zeros(1, 16, 2, 3)

    with pytest.raises(ValueError, match="shape"):
        encoder(
            features,
            patch_valid_mask=torch.ones(1, 2, 2, dtype=torch.bool),
        )
    with pytest.raises(TypeError, match="torch.bool"):
        encoder(features, patch_valid_mask=torch.ones(1, 2, 3))
    with pytest.raises(ValueError, match="at least one patch"):
        encoder(
            features,
            patch_valid_mask=torch.zeros(1, 2, 3, dtype=torch.bool),
        )
