"""Small complete-pack stores and explicit recipes for CPU/GPU diagnostics."""

from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from src.tasks.ball_detection.data.datasets.contracts import SPLITS
from src.tasks.ball_detection.data.windows.all_frames import AllFrameWindowConfig
from src.tasks.ball_detection.data.windows.plan import (
    prepare_windows,
)
from src.tasks.ball_detection.models.mdd import (
    MDDHeatmapConfig,
    MDDMHCQueryConfig,
    MDDTemporalQueryConfig,
)
from src.tasks.ball_detection.training.temporal.configuration import (
    UpdateBudget,
)
from tests.support.tasks.ball_detection.training_data import (
    inputs,
    point,
    web,
    web_frame,
)


def prepare_fixture(directory: Path, *, native_fps: str = "30") -> Path:
    dense = [
        web_frame(i, point(xy=(10.,12.))) if i < 40 or i >= 96 else
        web_frame(i) if i < 72 else web_frame(i, point("out_of_frame"))
        for i in range(144)
    ]
    sparse = [web_frame(i, point(xy=(10.,12.))) if i == 5 else web_frame(i, reviewed=False) for i in range(128)]
    web(directory, [*((split, "dense", dense) for split in SPLITS), ("train", "sparse", sparse)], size=(24,24), fps=native_fps)
    prepared = directory / "prepared"
    prepare_windows(inputs(directory, "web"), prepared, configs=[AllFrameWindowConfig(t) for t in (32,64,128)])
    return prepared


def small_model(
    architecture: str, *, frames: int = 32, dropout: float = 0.2
) -> MDDHeatmapConfig | MDDTemporalQueryConfig:
    cls = dict(
        dpt=MDDHeatmapConfig,
        query=MDDTemporalQueryConfig,
    )[architecture]
    return cast(
        MDDHeatmapConfig | MDDTemporalQueryConfig,
        cls(
            stem_channels=(4, 4, 8, 8),
            mixed_channels=(8, 16),
            residual_blocks=(0,) * 6,
            decoder_channels=8,
            dim=16,
            heads=2,
            layers=1,
            ffn_dim=64,
            dropout=dropout,
            rope_base=10000.0,
            activation_checkpointing=False,
            encoder_variant="convnext_v2",
            temporal_mixing="factorized",
            input_channels=5,
            frames=frames,
            frame_chunk_size=None,
        ),
    )


def update_budget(**overrides: Any) -> UpdateBudget:
    values: dict[str, Any] = dict(
        updates=3,
        input_frames=128,
        microbatch_windows=1,
        learning_rate=0.001,
        warmup_updates=1,
        minimum_lr_ratio=0.1,
        weight_decay=0.01,
        gradient_clip=1.0,
        evaluation_interval=3,
        checkpoint_interval=1,
        seed=42,
        sigma_ratio=0.012,
        gamma=2.0,
        schedule_updates=3,
        schedule_offset=0,
        initial_learning_rate=0.001,
        freeze_updates=0,
        encoder_lr_ratio=1.0,
        optimizer_transfer="fresh",
    )
    values.update(overrides)
    return UpdateBudget(**values)


def small_mhc_model(*, frames: int = 64, **overrides: Any) -> MDDMHCQueryConfig:
    """Small spatial widths; real four-stream, head-width-64 mHC computation."""
    values = dict(
        asdict(small_model("query", frames=frames)),
        dim=64,
        heads=1,
        ffn_dim=192,
        encoder_variant="x3d_csn",
        temporal_mixing="depthwise3d",
        residual_blocks=(0, 1, 1, 1, 1, 1),
        num_streams=4,
        mhc_coefficient_dim=64,
        mhc_sinkhorn_iters=20,
        mhc_eps=1e-6,
        mhc_residual_identity_bias=4.0,
        mhc_update_scale_init=0.0,
    )
    values.update(overrides)
    return MDDMHCQueryConfig(**values)


def model_yaml(architecture: str, frames: int = 32) -> dict[str, Any]:
    return dict(
        name=dict(
            dpt="mdd_dpt_heatmap",
            query="mdd_temporal_query",
        )[architecture],
        **asdict(small_model(architecture, frames=frames)),
    )
