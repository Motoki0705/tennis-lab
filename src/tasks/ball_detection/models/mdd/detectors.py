from __future__ import annotations

from typing import Self, cast

import torch
from torch import Tensor, nn

from src.tasks.ball_detection.models.mdd.attention import QueryFusionBlock
from src.tasks.ball_detection.models.mdd.cnn_encoder import build_mdd_encoder
from src.tasks.ball_detection.models.mdd.config import (
    MDDHeatmapConfig,
    MDDMHCQueryConfig,
    MDDTemporalQueryConfig,
)
from src.tasks.ball_detection.models.mdd.execution import (
    checkpoint_call,
    decode_frame_heatmaps,
)
from src.tasks.ball_detection.preprocessing.rgb_mdd import RGBToRGBMDD
from src.utils.models.components.ffn_layers import SwiGLU
from src.utils.models.dpt import DPTDecoder


class MDDDPTDetector(nn.Module):
    """RGB -> fixed FP32 MDD -> deep CNN -> frame-local DPT -> /4 heatmap logits."""
    def __init__(self, config: MDDHeatmapConfig, *, mdd_a: float = .2, mdd_b: float = .15) -> None:
        super().__init__()
        self.config = config
        self.mdd = RGBToRGBMDD(mdd_a, mdd_b, frames=config.frames)
        self.encoder = build_mdd_encoder(config)
        self.decoder = DPTDecoder(encoder_channels=self.encoder.feature_channels,
                                  decoder_channels=config.decoder_channels, reassemble_factors=(1., 1., 1., 1.),
                                  block_style="residual")
        self.head = nn.Sequential(nn.Conv2d(config.decoder_channels, config.decoder_channels // 2, 3, padding=1),
                                  nn.GELU(), nn.Conv2d(config.decoder_channels // 2, 1, 1))

    def forward(self, rgb: Tensor) -> Tensor:
        features = self.encoder(self.mdd(rgb))
        # Produce logits on the declared /4 target grid; do not upscale the target to RGB size.
        return decode_frame_heatmaps(self.decoder, self.head, features,
            output_size=((rgb.shape[-2] + 3) // 4, (rgb.shape[-1] + 3) // 4),
            frame_chunk_size=self.config.frame_chunk_size, activation_checkpointing=self.config.activation_checkpointing)


class DeepMDDQueryDetector(nn.Module):
    """Regress per-frame coordinates from an explicitly sized RGB+MDD sequence."""

    def __init__(self, config: MDDTemporalQueryConfig, *, mdd_a: float = .2, mdd_b: float = .15) -> None:
        super().__init__()
        self.config = config
        self.mdd = RGBToRGBMDD(mdd_a, mdd_b, frames=config.frames)
        self.encoder = build_mdd_encoder(config)
        self.projection = nn.Linear(config.mixed_channels[-1], config.dim)
        self.spatial_position = nn.Linear(2, config.dim)
        self._build_query_modules(config)
        self.encoder_frozen = False
        self.head = nn.Sequential(nn.LayerNorm(config.dim), nn.Linear(config.dim, 2))

    def _build_query_modules(self, config: MDDTemporalQueryConfig) -> None:
        if isinstance(config, MDDMHCQueryConfig):
            raise ValueError("mHC query config requires DeepMDDMHCQueryDetector")
        self.ball_query = nn.Parameter(torch.randn(config.dim) * .02)
        self.blocks = nn.ModuleList(QueryFusionBlock(config, ffn=nn.Sequential(
            SwiGLU(config.dim, config.ffn_dim), nn.Dropout(config.dropout))) for _ in range(config.layers))

    def freeze_encoder(self, frozen: bool) -> None:
        self.encoder_frozen = frozen
        self.encoder.requires_grad_(not frozen)
        self.encoder.train(self.training and not frozen)

    def train(self, mode: bool = True) -> Self:
        super().train(mode)
        if self.encoder_frozen:
            self.encoder.eval()
        return self

    def encode_queries(self, rgb: Tensor, timestamps: Tensor) -> Tensor:
        features = self.encoder(self.mdd(rgb))
        feature = features[-1]
        b, t, _, h, w = feature.shape
        patches = self.projection(feature.flatten(-2).transpose(-1, -2))
        yy = torch.arange(h, device=feature.device, dtype=feature.dtype) * 64
        xx = torch.arange(w, device=feature.device, dtype=feature.dtype) * 64
        yy = (yy + (yy + 63).clamp_max(rgb.shape[-2] - 1)) / (2 * (rgb.shape[-2] - 1))
        xx = (xx + (xx + 63).clamp_max(rgb.shape[-1] - 1)) / (2 * (rgb.shape[-1] - 1))
        y, x = torch.meshgrid(yy, xx, indexing="ij")
        patches = patches + self.spatial_position(torch.stack((x, y), -1).reshape(h * w, 2))[None, None]
        query = self.ball_query.expand(b, t, *self.ball_query.shape)
        for block in self.blocks:
            # Retain block inputs and shared patches; recompute attention/FFN per block.
            query = checkpoint_call(block, query, patches, timestamps - timestamps[:, :1],
                                    enabled=self.config.activation_checkpointing and self.training)
        return query

    def forward(self, rgb: Tensor, timestamps: Tensor) -> Tensor:
        query = self.encode_queries(rgb, timestamps)
        return cast(Tensor, self.head(query).float().sigmoid())
