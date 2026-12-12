from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from src.tasks.ball_detection.model_io.contracts import BallPrediction
from src.tasks.ball_detection.model_io.mdd_hybrid import (
    MDDHybridAdapter,
    build_mdd_hybrid_detector,
)
from src.tasks.ball_detection.model_io.mdd_query import MDDQueryInput
from src.tasks.ball_detection.model_io.predict import predict_coordinates
from src.tasks.ball_detection.models.mdd import (
    DeepMDDHybridDetector,
    DeepMDDQueryDetector,
    MDDHybridConfig,
    MDDHybridOutput,
    MDDPretrainConfig,
)
from src.utils.data.heatmaps import generate_gaussian_heatmaps


def config() -> MDDHybridConfig:
    return MDDHybridConfig(
        stem_channels=(4, 4, 8, 8), mixed_channels=(8, 16), residual_blocks=(0,) * 6,
        decoder_channels=8, dim=16, heads=2, layers=1, ffn_dim=64, dropout=0.,
        rope_base=10000., activation_checkpointing=False, encoder_variant="convnext_v2",
        temporal_mixing="factorized", input_channels=5,
    )


def inputs(height: int = 65, width: int = 129) -> MDDQueryInput:
    return MDDQueryInput(torch.randint(256, (1, 32, 3, height, width), dtype=torch.uint8),
                         torch.arange(32)[None].float() / 30)


def test_query_broadcast_and_all_four_encoder_levels_reach_dpt() -> None:
    torch.set_num_threads(2)
    model = DeepMDDHybridDetector(config()).eval()
    source = inputs()
    captured: dict[str, Any] = {}

    def encoder_hook(module: nn.Module, args: tuple, output: tuple[Tensor, ...]) -> None:
        captured["encoder"] = output

    def query_hook(module: nn.Module, args: tuple, output: Tensor) -> None:
        captured["query"] = output

    def decoder_hook(module: nn.Module, args: tuple) -> None:
        captured["dpt"] = args[0]

    handles = [model.encoder.register_forward_hook(encoder_hook), model.blocks[-1].register_forward_hook(query_hook),
               model.decoder.register_forward_pre_hook(decoder_hook)]
    output = model(source.rgb, source.timestamps)
    for handle in handles:
        handle.remove()
    features = captured["encoder"]
    assert [f.shape[-2:] for f in features] == [(9, 17), (5, 9), (3, 5), (2, 3)]
    for level in range(3):
        torch.testing.assert_close(captured["dpt"][level], features[level].flatten(0, 1), rtol=0, atol=0)
    deepest = captured["dpt"][-1].reshape(1, 32, 32, 2, 3)
    torch.testing.assert_close(deepest[:, :, :16], features[-1], rtol=0, atol=0)
    torch.testing.assert_close(deepest[:, :, 16:], captured["query"][..., None, None].expand(-1, -1, -1, 2, 3), rtol=0, atol=0)
    assert model.decoder.encoder_channels == (8, 8, 8, 32)
    assert output.heatmap_logits.shape == (1, 32, 17, 33)
    assert output.presence_logits.shape == (1, 32)
    assert not hasattr(model, "head")  # No coordinate-regression head survives.


@pytest.mark.parametrize("subpixel", [True, False])
def test_prediction_uses_native_grid_and_never_emits_absent_coordinates(subpixel: bool) -> None:
    uv = torch.tensor([.333, .621]).expand(1, 32, 2).clone()
    uv[:, 0], uv[:, 2] = 0., 1.
    heatmaps = generate_gaussian_heatmaps((16, 32), uv, .1).clamp(1e-6, 1 - 1e-6)
    presence = torch.full((1, 32), 9.)
    presence[:, 1::2] = -9.
    adapter = MDDHybridAdapter(config(), presence_threshold=.5, subpixel=subpixel)
    decoded = adapter.decode_output(MDDHybridOutput(torch.logit(heatmaps), presence))
    assert isinstance(decoded, BallPrediction)
    assert decoded.coords.device.type == "cpu" and decoded.heatmaps.dtype == torch.float32
    torch.testing.assert_close(decoded.heatmaps, heatmaps)
    assert decoded.present[0].tolist() == [i % 2 == 0 for i in range(32)]
    assert torch.isnan(decoded.coords[~decoded.present]).all()
    assert (decoded.confidence[~decoded.present] == 0).all()
    assert not decoded.candidates.valid[~decoded.present].any()
    assert not decoded.candidates.coords[~decoded.present].any()
    assert not decoded.candidates.scores[~decoded.present].any()
    assert not decoded.candidates.patch_valid[~decoded.present].any()
    assert not decoded.candidates.patches[~decoded.present].any()
    if subpixel:
        torch.testing.assert_close(decoded.coords[decoded.present], uv[decoded.present], atol=1e-6, rtol=0)
    else:
        expected = (uv * torch.tensor([31., 15.])).round() / torch.tensor([31., 15.])
        torch.testing.assert_close(decoded.coords[decoded.present], expected[decoded.present])
    # /4 grid uses endpoint normalization, not a naive multiply-by-four.
    pixels = decoded.coords[decoded.present] * torch.tensor([127., 63.])
    assert torch.isfinite(pixels).all() and len(pixels) == 16
    if subpixel:
        torch.testing.assert_close(pixels, uv[decoded.present] * torch.tensor([127., 63.]), atol=1e-4, rtol=0)


def test_bound_hybrid_graph_and_coordinate_only_consumer_rejection() -> None:
    torch.set_num_threads(2)
    pair = build_mdd_hybrid_detector(config(), presence_threshold=.75)
    model = pair.model.eval()
    source = inputs(33, 49)
    model.compile(backend="eager", fullgraph=True, dynamic=False)
    output = pair.run(source)
    assert output.heatmaps.shape == (1, 32, 9, 13) and output.present.shape == (1, 32)
    with pytest.raises(ValueError, match="hybrid presence"):
        predict_coordinates(model, dict(rgb=source.rgb, timestamps=source.timestamps), torch.device("cpu"))


def query_checkpoint(path: Path, *, cfg: MDDPretrainConfig, parent: Path) -> DeepMDDQueryDetector:
    model = DeepMDDQueryDetector(cfg)
    with torch.no_grad():
        for i, p in enumerate(model.parameters()):
            p.fill_((i + 1) / 100)
    contract = model.mdd.input_contract()
    recipe = dict(model=asdict(cfg), input_contract=contract, image_decode={}, manifest_sha256="fixture",
                  parent=dict(checkpoint=str(parent), input_contract=contract, image_decode={}))
    torch.save(dict(schema="mdd_query_posttraining.v1", stage="query_posttraining", recipe=recipe,
                    model_config=asdict(cfg), state_dict=model.state_dict(), global_step=321), path)
    return model


@pytest.mark.parametrize("threshold", [0., 1., float("nan"), float("inf"), True])
def test_presence_threshold_must_be_explicit_and_valid(threshold: float) -> None:
    with pytest.raises(ValueError, match="presence_threshold"):
        MDDHybridAdapter(config(), presence_threshold=threshold)


@pytest.mark.parametrize("violation", ["frames", "presence_shape", "nan", "dtype"])
def test_rejects_invalid_hybrid_logits(violation: str) -> None:
    heatmap = torch.zeros(1, 32, 4, 4)
    presence = torch.zeros(1, 32)
    if violation == "frames":
        heatmap = heatmap[:, :16]
    elif violation == "presence_shape":
        presence = presence[..., None]
    elif violation == "nan":
        presence[:, 0] = float("nan")
    elif violation == "dtype":
        heatmap = heatmap.long()
    with pytest.raises(ValueError, match="Hybrid"):
        MDDHybridAdapter(config(), presence_threshold=.5).decode_output(MDDHybridOutput(heatmap, presence))
