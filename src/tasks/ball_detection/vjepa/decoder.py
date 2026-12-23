"""The small trainable part: one V-JEPA time step to two ball heatmaps."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor, nn

from src.tasks.ball_detection.evaluation.top_point.cases import SOURCE_SIZE
from src.tasks.ball_detection.vjepa.features import FeaturePins
from src.tasks.ball_detection.vjepa.grid import PAIR, Size
from src.tennis_scene.analytics.ingest.input_files import FileRef
from src.utils.models.dpt import DPTDecoder, DPTFeatureFusionBlock

SCHEMA = "ball_vjepa_decoder.v1"
UPSCALE = 4  # heatmap cells per feature cell


@dataclass(frozen=True)
class DecoderConfig:
    grid: Size
    channels: int
    decoder_channels: int

    @property
    def heatmap(self) -> Size:
        return self.grid[0] * UPSCALE, self.grid[1] * UPSCALE


class VJEPABallDecoder(nn.Module):
    """``[B, D, H, W]`` features to ``[B, 2, 4H, 4W]`` logits, first and second frame.

    Only the last encoder layer is saved, so all four DPT levels see the same
    normalized features at 4, 2, 1 and 1/2 times their resolution. The deepest
    level has no skip input: its ``skip_block`` (two convolutions, 295,168
    parameters at 128 channels) is part of ``DPTDecoder`` and is never trained.
    """

    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        self.config = config
        width = config.decoder_channels
        self.norm = nn.LayerNorm(config.channels)
        self.decoder = DPTDecoder(
            encoder_channels=(config.channels,) * 4, decoder_channels=width,
            reassemble_factors=(UPSCALE, 2.0, 1.0, 0.5), block_style="residual",
        )
        self.head = nn.Sequential(
            nn.Conv2d(width, width // 2, 3, padding=1), nn.GELU(), nn.Conv2d(width // 2, PAIR, 1)
        )

    @property
    def untrained_parameters(self) -> int:
        deepest = cast(DPTFeatureFusionBlock, self.decoder.fusion_blocks[-1])
        return sum(parameter.numel() for parameter in deepest.skip_block.parameters())

    def forward(self, features: Tensor) -> Tensor:
        normalized = self.norm(features.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return cast(Tensor, self.head(self.decoder((normalized,) * 4)))


def decode_logits(
    model: VJEPABallDecoder, saved: Tensor, device: torch.device
) -> Tensor:
    """FP32 logits of BF16 ``[B, H, W, D]`` features: BF16 autocast on CUDA, FP32 on CPU."""
    expected = (*model.config.grid, model.config.channels)
    if saved.shape[1:] != expected:
        raise ValueError(f"Expected [B, {', '.join(map(str, expected))}] features, got {tuple(saved.shape)}")
    features = saved.to(device, non_blocking=True).float().permute(0, 3, 1, 2)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(features)
    return cast(Tensor, logits.float())


def decoder_payload(
    model: VJEPABallDecoder, pins: FeaturePins, training: dict[str, Any]
) -> dict[str, Any]:
    return dict(
        schema=SCHEMA, model=asdict(model.config), features=asdict(pins),
        source_size=list(SOURCE_SIZE), state_dict=model.state_dict(), training=training,
    )


def load_decoder(path: Path, digest: str, pins: FeaturePins) -> VJEPABallDecoder:
    """Restore the weights strictly, for the features they were trained on."""
    saved = torch.load(FileRef(path, digest).verify(), map_location="cpu", weights_only=True)
    if saved["schema"] != SCHEMA or saved["source_size"] != list(SOURCE_SIZE):
        raise ValueError(f"{path}: not a {SCHEMA} artifact")
    if saved["features"] != asdict(pins):
        raise ValueError(f"{path}: trained on other features than {pins.version}")
    config = saved["model"]
    model = VJEPABallDecoder(DecoderConfig(**{**config, "grid": tuple(config["grid"])}))
    model.load_state_dict(saved["state_dict"], strict=True)
    model.eval()
    return model
