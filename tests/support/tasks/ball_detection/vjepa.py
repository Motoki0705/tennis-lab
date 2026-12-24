"""Small feature versions with the file layout and digests of the saved V-JEPA features."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import save_file
from torch import Tensor

from src.tasks.ball_detection.evaluation.top_point.cases import SOURCE_SIZE, Case
from src.tasks.ball_detection.vjepa.features import FeaturePins
from tests.support.tasks.ball_detection.top_point import digest, write_json

VERSION = "test-features-v1"


def source_frames(count: int) -> np.ndarray:
    """The nearest 60000/1001 fps source frame of every 30 Hz time, as in the #4891 table.

    The table also stops at the last source frame; that limit is not needed here.
    """
    frames: np.ndarray = np.floor(np.arange(count) * 60000 / 1001 / 30 + 0.5).astype(np.int64)
    return frames


def case(clip: str, camera: str, xy: np.ndarray, frame: np.ndarray | None = None) -> Case:
    frame = source_frames(len(xy)) if frame is None else frame
    return Case(clip, camera, frame, np.asarray(xy, np.float64), "0" * 64, int(frame[-1]) + 1, 60000 / 1001)


def write_features(root: Path, views: Iterable[tuple[Case, str, Tensor]]) -> FeaturePins:
    """One directory per view, then the version and the manifest. All digests agree."""
    rows: list[dict[str, Any]] = []
    identity: dict[str, Any] = {}
    for view, split, features in views:
        identity = dict(
            version=VERSION, kind="video", frame_stride=2, grid=list(features.shape[1:3]), dim=features.shape[3]
        )
        name = f"{view.clip}-{view.camera}"
        (root / name).mkdir(parents=True)
        path = root / name / "features.safetensors"
        save_file({"features": features.to(torch.bfloat16).contiguous()}, path)
        shape = list(features.shape)
        row = dict(clip=view.clip, camera=view.camera, split=split, shape=shape,
                   file=f"{name}/{path.name}", sha256=digest(path), meta=f"{name}/meta.json")
        row["meta_sha256"] = write_json(root / name / "meta.json", dict(
            identity=identity, input=dict(clip=view.clip, camera=view.camera, split=split), shape=shape,
            dtype="bf16", frame=view.frame.tolist(), sha256=row["sha256"],
        ))
        rows.append(row)
    version = write_json(root / "version.json", dict(identity=identity))
    return FeaturePins(VERSION, write_json(
        root / "manifest.json", dict(identity=identity, version_sha256=version, examples=rows)
    ))


def readable_ball(
    seed: int, *, frames: int, grid: tuple[int, int] = (6, 10), channels: int = 16
) -> tuple[np.ndarray, Tensor]:
    """Unrelated points for every frame, and noisy features that carry them.

    The feature cell of each point holds a code for the frame of its pair and
    for the position inside the cell, so both frames are recoverable from one
    time step. An odd last frame has no partner.
    """
    generator = np.random.default_rng(seed)
    size = np.array(SOURCE_SIZE)
    cells = np.array(grid[::-1])
    xy = generator.uniform(0.05, 0.95, (frames, 2)) * size
    codes = np.random.default_rng(0).normal(size=(2, 5, channels))  # the same code in every view
    features = generator.normal(scale=0.3, size=((frames + 1) // 2, *grid, channels))
    for k, point in enumerate((xy + 0.5) * cells / size):
        column, row = point.astype(int)
        offset = np.pi * (point - (column, row))
        code = np.concatenate([[1.0], np.sin(offset), np.cos(offset)])
        features[k // 2, row, column] += code @ codes[k % 2]
    return xy, torch.from_numpy(features)
