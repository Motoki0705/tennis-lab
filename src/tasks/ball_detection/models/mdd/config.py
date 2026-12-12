from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.utils.models.components.ffn_layers import default_ffn_dim
from src.utils.models.components.mhc import MHCConfig


@dataclass(frozen=True)
class TemporalModelConfig:
    """Shared explicit RGB+MDD sequence and encoder contract."""

    stem_channels: tuple[int, int, int, int]
    mixed_channels: tuple[int, int]
    residual_blocks: tuple[int, int, int, int, int, int]
    decoder_channels: int
    dim: int
    heads: int
    layers: int
    ffn_dim: int
    dropout: float
    rope_base: float
    activation_checkpointing: bool
    encoder_variant: str
    temporal_mixing: str
    input_channels: int
    frames: int
    frame_chunk_size: int | None

    def __post_init__(self) -> None:
        if type(self.input_channels) is not int or self.input_channels != 5:
            raise ValueError("Temporal models require five-channel RGB+MDD input")
        if type(self.frames) is not int or self.frames < 1:
            raise ValueError("MDD requires a positive number of real frames")
        if self.frame_chunk_size is not None and (type(self.frame_chunk_size) is not int or self.frame_chunk_size < 1):
            raise ValueError("frame_chunk_size must be null or a positive integer")
        if type(self.activation_checkpointing) is not bool:
            raise ValueError("activation_checkpointing must be boolean")
        if self.encoder_variant not in {"convnext_v2", "x3d_csn"}:
            raise ValueError("Unknown CNN encoder variant")
        if self.temporal_mixing not in {"factorized", "depthwise3d"}:
            raise ValueError("Unknown CNN temporal mixing")
        if (self.encoder_variant == "x3d_csn") != (self.temporal_mixing == "depthwise3d"):
            raise ValueError("x3d_csn requires depthwise3d temporal mixing exclusively")
        if len(self.stem_channels) != 4 or len(self.mixed_channels) != 2 or len(self.residual_blocks) != 6:
            raise ValueError("Require four stem, two mixed stages and six residual depths")
        if any(type(v) is not int or v < 1 for v in (*self.stem_channels, *self.mixed_channels, self.decoder_channels)):
            raise ValueError("CNN channels must be positive integers")
        if any(type(v) is not int or v < 0 for v in self.residual_blocks):
            raise ValueError("Residual depths must be nonnegative integers")
        if self.encoder_variant == "x3d_csn" and self.residual_blocks[0] != 0:
            raise ValueError("The X3D/CSN spatial stem requires residual_blocks[0]=0")
        if self.heads < 1 or self.dim < 4 or self.dim % (2 * self.heads) or self.layers < 1:
            raise ValueError("Query head dimensions must be positive and even")
        if self.ffn_dim != default_ffn_dim(self.dim):
            raise ValueError("SwiGLU width must follow 8/3 dim rounded up to a multiple of 64")
        if not 0 <= self.dropout < 1 or not self.rope_base > 1:
            raise ValueError("Invalid dropout or RoPE base")


@dataclass(frozen=True)
class MDDHeatmapConfig(TemporalModelConfig):
    """Explicit temporal contract for direct RGB+MDD heatmap learning."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.decoder_channels < 2:
            raise ValueError("Heatmap DPT decoder_channels must be at least two")

    @classmethod
    def load(cls, path: Path) -> MDDHeatmapConfig:
        return cls(**_temporal_config_fields(path, "mdd_dpt_heatmap", cls))


@dataclass(frozen=True)
class MDDTemporalQueryConfig(TemporalModelConfig):
    """Direct coordinates with a saved RGB+MDD sequence length."""

    @classmethod
    def load(cls, path: Path) -> MDDTemporalQueryConfig:
        return cls(**_temporal_config_fields(path, "mdd_temporal_query", cls))


@dataclass(frozen=True)
class MDDMHCQueryConfig(MDDTemporalQueryConfig):
    """Four query streams with one mHC span per temporal-attention/FFN pair."""

    num_streams: int
    mhc_coefficient_dim: int
    mhc_sinkhorn_iters: int
    mhc_eps: float
    mhc_residual_identity_bias: float
    mhc_update_scale_init: float

    def __post_init__(self) -> None:
        MDDTemporalQueryConfig.__post_init__(self)
        if self.encoder_variant != "x3d_csn":
            raise ValueError("mHC queries require the explicit X3D/CSN encoder")
        if type(self.num_streams) is not int or self.num_streams != 4:
            raise ValueError("mHC queries require exactly four learned streams")
        if type(self.dim) is not int or type(self.heads) is not int or self.dim != 64 * self.heads:
            raise ValueError("mHC attention requires head width 64 (heads=dim/64)")
        # The shared component owns numerical validation; do not duplicate it.
        self.mhc_config()

    def mhc_config(self) -> MHCConfig:
        return MHCConfig(
            dim=self.dim,
            num_streams=self.num_streams,
            coefficient_dim=self.mhc_coefficient_dim,
            sinkhorn_iters=self.mhc_sinkhorn_iters,
            eps=self.mhc_eps,
            residual_identity_bias=self.mhc_residual_identity_bias,
            update_scale_init=self.mhc_update_scale_init,
        )

    @classmethod
    def load(cls, path: Path) -> MDDMHCQueryConfig:
        return cls(**_temporal_config_fields(path, "mdd_mhc_query", cls))


def _temporal_config_fields(path: Path, name: str, config_type: type[TemporalModelConfig], *,
                            optional_defaults: dict[str, Any] | None = None) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict) or raw.pop("name", None) != name:
        raise ValueError(f"Expected {name} model config")
    if optional_defaults is not None:
        for key, value in optional_defaults.items():
            if key not in raw:
                raw[key] = value
    if set(raw) != set(config_type.__dataclass_fields__):
        raise ValueError("Temporal model configuration must declare every field exactly")
    for key in ("stem_channels", "mixed_channels", "residual_blocks"):
        raw[key] = tuple(raw[key])
    return raw
