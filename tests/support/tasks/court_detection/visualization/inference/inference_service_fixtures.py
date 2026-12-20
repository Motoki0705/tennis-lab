from __future__ import annotations

from pathlib import Path

import torch

from src.tasks.court_detection.data.bundle_state import serialize_target_bundle
from src.tasks.court_detection.data.contracts import (
    CourtTargetBundleSpec,
    CourtTargetSpec,
)
from src.tasks.court_detection.visualization.inference.checkpoints import (
    CourtCheckpointInfo,
    CourtHeadSpec,
)
from src.utils.schema.court import GROUND_COURT_KP_NAMES


def _info(
    heads: tuple[CourtHeadSpec, ...],
    *,
    path: Path = Path("/tmp/epoch.ckpt"),
) -> CourtCheckpointInfo:
    try:
        stat = path.stat()
        size_bytes, modified_ns = stat.st_size, stat.st_mtime_ns
    except OSError:
        size_bytes, modified_ns = 1, 1
    return CourtCheckpointInfo(
        id="run/checkpoints/epoch.ckpt",
        path=path,
        label="run/checkpoints/epoch",
        model="court_hierarchical",
        metadata_source="checkpoint",
        supported=True,
        reason=None,
        heads=heads,
        size_bytes=size_bytes,
        modified_ns=modified_ns,
    )


def _write_checkpoint(
    path: Path,
    *,
    bundle: dict[str, object] | None,
    config: dict[str, object] | None = None,
) -> None:
    hyper_parameters: dict[str, object] = {
        "config": config if config is not None else {}
    }
    if bundle is not None:
        hyper_parameters["target_bundle_state"] = bundle
    torch.save({"hyper_parameters": hyper_parameters, "state_dict": {}}, path)


def _kp_bundle() -> dict[str, object]:
    return dict(
        serialize_target_bundle(
            CourtTargetBundleSpec(
                {
                    "kp": CourtTargetSpec(
                        kind="kp",
                        schema="fixture_kp14",
                        output_channels=14,
                        channel_names=GROUND_COURT_KP_NAMES,
                        target_dtype=torch.float32,
                        precomputed=False,
                    )
                }
            )
        )
    )
