from __future__ import annotations

from pathlib import Path

import torch

from src.tasks.court_detection.configuration import CourtLossConfig
from src.tasks.court_detection.data.contracts import (
    CourtTargetBundleSpec,
    CourtTargetSpec,
)
from src.tasks.court_detection.model_io.adapters import CourtModelIOAdapter
from src.tasks.court_detection.model_io.contracts import (
    CourtModelSpec,
)

_CONFIG_DIR = Path(__file__).resolve().parents[5] / "src/tasks/court_detection/configs"


def _bundle(*, kp_schema: str = "test_kp") -> CourtTargetBundleSpec:
    return CourtTargetBundleSpec(
        {
            "kp": CourtTargetSpec(
                kind="kp",
                schema=kp_schema,
                output_channels=2,
                channel_names=("left", "right"),
                target_dtype=torch.float32,
                precomputed=False,
            ),
            "seg": CourtTargetSpec(
                kind="seg",
                schema="test_seg",
                output_channels=3,
                channel_names=("background", "a", "b"),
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
        }
    )


def _adapter(bundle: CourtTargetBundleSpec) -> CourtModelIOAdapter:
    return CourtModelIOAdapter(
        CourtModelSpec(
            target_bundle=bundle,
            in_channels=3,
            short_side=32,
        ),
        loss_config=CourtLossConfig.from_mapping(
            {
                "seg": {"ce_weight": 1.0, "dice_weight": 1.0, "weight": 1.0},
                "kp": {"focal_gamma": 2.0, "weight": 1.0},
                "line": {
                    "bce_weight": 1.0,
                    "dice_weight": 1.0,
                    "pos_weight": 1.0,
                    "weight": 1.0,
                },
                "pose": {
                    "enabled": False,
                    "translation_weight": 0.0,
                    "rotation_weight": 0.0,
                    "focal_weight": 0.0,
                },
                "consistency": {
                    "enabled": False,
                    "weight": 0.0,
                    "temperature": 1.0,
                    "huber_delta": 0.01,
                    "min_depth_m": 0.1,
                    "depth_scale_m": 1.0,
                    "cheirality_weight": 0.0,
                    "warmup_fraction": 0.0,
                    "gradient_flow": "both",
                },
            }
        ),
    )
