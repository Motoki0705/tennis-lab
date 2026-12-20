"""Tests for Court model composition and bundle-derived heads."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import pytest
import torch
from hydra import compose, initialize_config_dir
from torch import nn

from src.tasks.court_detection.configuration import (
    CourtDecoderConfig,
    CourtDenseHeadBranchConfig,
    CourtDenseHeadConfig,
    CourtEncoderConfig,
    CourtModelConfig,
    CourtTransformerEncoderConfig,
)
from src.tasks.court_detection.data.contracts import (
    CourtTargetBundleSpec,
    CourtTargetKind,
    CourtTargetSpec,
)
from src.tasks.court_detection.model_io.adapters import CourtModelIOAdapter
from src.tasks.court_detection.model_io.factory import build_court_detection_pair
from src.tasks.court_detection.models import dinov3_dpt as model_module
from src.tasks.court_detection.models.dinov3_dpt import (
    CourtDINOv3Encoder,
    CourtHierarchicalModel,
    build_court_decoder,
)

_CONFIG_DIR = Path(__file__).resolve().parents[5] / "src/tasks/court_detection/configs"


def _bundle() -> CourtTargetBundleSpec:
    return CourtTargetBundleSpec(
        {
            "kp": CourtTargetSpec(
                kind="kp",
                schema="test_kp",
                output_channels=7,
                channel_names=tuple(f"kp_{index}" for index in range(7)),
                target_dtype=torch.float32,
                precomputed=False,
            ),
            "seg": CourtTargetSpec(
                kind="seg",
                schema="test_seg",
                output_channels=7,
                channel_names=tuple(f"class_{index}" for index in range(7)),
                target_dtype=torch.long,
                precomputed=True,
            ),
            "line": CourtTargetSpec(
                kind="line",
                schema="test_line",
                output_channels=1,
                channel_names=("line",),
                target_dtype=torch.float32,
                precomputed=True,
            ),
            "semantic_line": CourtTargetSpec(
                kind="semantic_line",
                schema="test_semantic_line",
                output_channels=12,
                channel_names=tuple(f"line_class_{index}" for index in range(12)),
                target_dtype=torch.long,
                precomputed=True,
            ),
        }
    )


def test_dinov3_dpt_factory_binds_exact_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle = _bundle()
    expected = object.__new__(CourtHierarchicalModel)
    nn.Module.__init__(expected)
    expected.in_channels = 3
    expected.target_bundle_spec = bundle
    encoder = object.__new__(CourtDINOv3Encoder)
    nn.Module.__init__(encoder)
    expected.encoder = encoder

    def fake_from_config(
        config: object,
        selected_bundle: CourtTargetBundleSpec,
    ) -> CourtHierarchicalModel:
        _ = config
        assert selected_bundle == bundle
        return expected

    monkeypatch.setattr(
        CourtHierarchicalModel,
        "from_config",
        staticmethod(fake_from_config),
    )
    with initialize_config_dir(config_dir=str(_CONFIG_DIR), version_base="1.3"):
        config = compose(
            config_name="train",
            overrides=[
                f"paths.project_root={tmp_path}",
                "data/processing=all",
            ],
        )

    pair = build_court_detection_pair(config, target_bundle=bundle)

    assert pair.model is expected
    assert isinstance(pair.adapter, CourtModelIOAdapter)
    assert pair.adapter.spec.target_bundle == bundle


def test_decoder_factory_rejects_a_typed_dpt_size_channel_mismatch() -> None:
    config = CourtDecoderConfig(
        name="dpt",
        size="tiny",
        channels=65,
        reassemble_factors=(4.0, 2.0, 1.0, 0.5),
    )

    with pytest.raises(ValueError, match="size preset"):
        build_court_decoder(config=config, encoder_channels=(8, 8, 8, 8))


class _TinyEncoder(nn.Module):
    feature_channels = (4, 4, 4, 4)
    requires_prepared_features = False

    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Conv2d(3, 4, kernel_size=1)

    def forward(self, images: torch.Tensor):
        feature = self.projection(images)
        return (feature, feature, feature, feature)


class _TinyDecoder(nn.Module):
    output_channels = 4

    def forward(self, features):
        assert all(feature is not None for feature in features)
        return features[0]


@pytest.mark.parametrize(
    "kinds",
    [
        ("kp",),
        ("seg",),
        ("line",),
        ("semantic_line",),
        ("kp", "seg"),
        ("kp", "line"),
        ("seg", "line"),
        ("kp", "seg", "line", "semantic_line"),
    ],
)
def test_shared_decoder_arbitrary_bundle_forward_backward(
    monkeypatch,
    kinds: tuple[CourtTargetKind, ...],
) -> None:
    encoder = _TinyEncoder()
    decoder = _TinyDecoder()
    monkeypatch.setattr(
        model_module,
        "build_court_encoder",
        lambda **kwargs: encoder,
    )
    monkeypatch.setattr(
        model_module,
        "build_court_decoder",
        lambda **kwargs: decoder,
    )
    config = CourtModelConfig(
        name="court_hierarchical",
        in_channels=3,
        encoder=CourtEncoderConfig(
            name="dinov3",
            repository_path=None,
            checkpoint_path=None,
            backbone_name=None,
            strict=None,
            train_mode=None,
            last_n_blocks=None,
            out_indices=None,
            layer_mode=None,
            lora=None,
        ),
        decoder=CourtDecoderConfig(
            name="dpt",
            size=None,
            channels=64,
            reassemble_factors=None,
        ),
        transformer_encoder=CourtTransformerEncoderConfig(
            name="transformer",
            enabled=True,
            dim=4,
            depth=1,
            num_heads=1,
            head_dim=4,
            ffn_dim=8,
            rope_dim=4,
            rope_theta=10000.0,
            dropout=0.0,
            attention_type="mha",
            n_kv_heads=None,
            ffn_type="swiglu",
        ),
        dense_head=CourtDenseHeadConfig(
            name="residual",
            normalization_groups=1,
            branches=MappingProxyType(
                {
                    kind: CourtDenseHeadBranchConfig(hidden_channels=4, depth=2)
                    for kind in ("kp", "seg", "line", "semantic_line")
                }
            ),
        ),
    )
    all_targets = _bundle().targets
    bundle = CourtTargetBundleSpec({kind: all_targets[kind] for kind in kinds})
    model = CourtHierarchicalModel(config, bundle)
    images = torch.randn(2, 3, 8, 8)

    assert model.transformer_enabled
    assert hasattr(model, "pose_head")
    assert any(
        name.startswith(("transformer_encoder.", "pose_head."))
        for name, _ in model.named_parameters()
    )
    expected_state_keys = {
        "encoder.projection.weight",
        "encoder.projection.bias",
    }
    state_keys = set(model.state_dict())
    assert expected_state_keys.issubset(state_keys)
    assert all(
        key.startswith(("encoder.", "transformer_encoder.", "pose_head."))
        or any(key.startswith(f"heads.{kind}.") for kind in kinds)
        for key in state_keys
    )
    outputs = model(images, *encoder(images)).dense_logits
    with pytest.raises(ValueError, match="requires all four feature maps"):
        model(
            images,
            patch_valid_mask=torch.ones(2, 8, 8, dtype=torch.bool),
        )
    loss = sum(value.square().mean() for value in outputs.values())
    loss.backward()

    expected_shapes: dict[CourtTargetKind, tuple[int, ...]] = {
        "kp": (2, 7, 8, 8),
        "seg": (2, 7, 8, 8),
        "line": (2, 1, 8, 8),
        "semantic_line": (2, 12, 8, 8),
    }
    assert {kind: value.shape for kind, value in outputs.items()} == {
        kind: expected_shapes[kind] for kind in kinds
    }
    assert encoder.projection.weight.grad is not None
