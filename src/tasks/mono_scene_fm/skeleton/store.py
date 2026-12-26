"""Pinned camera-local input, independent of teacher and reconstruction stores."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from src.tennis_scene.analytics.ingest.input_files import FileRef

from ..features.inputs import INPUT_SHA, Row, VideoInputs
from ..generate_dataset.inputs import Arrays
from .slots import VERSION

MANIFEST_SHA = "ce52521785fe534d3f6b058cd0f4e75a400aa0e20a854147fd173b891dc80a5e"


class Skeleton(NamedTuple):
    joints: Tensor  # F,4,17,4  (u, v, confidence, valid)
    camera: Tensor  # 3,7  [K | R | t]

    def to(self, device: torch.device) -> Skeleton:
        return Skeleton(*(x.to(device, non_blocking=True) for x in self))

    @classmethod
    def unpack(cls, flat: Tensor, frames: int) -> Skeleton:
        return cls(flat[:-21].view(frames, 4, 17, 4), flat[-21:].view(3, 7))


def checked(
    table: Arrays, uv: np.ndarray, score: np.ndarray, valid: np.ndarray
) -> Skeleton:
    if (
        valid.shape != (len(table["frame"]), 4, 17)
        or valid.dtype != bool
        or score.shape != valid.shape
        or uv.shape != (*valid.shape, 2)
        or uv.dtype != np.float32
        or score.dtype != np.float32
        or not np.isfinite(uv).all()
        or not np.isfinite(score).all()
        or np.any(uv[~valid])
        or np.any(score[~valid])
        or np.any((score[valid] < 0.15) | (score[valid] > 1))
    ):
        raise ValueError("Invalid skeleton measurements")
    joints = np.concatenate((uv, score[..., None], valid[..., None]), axis=-1)
    camera = np.column_stack((table["K"], table["R"], table["t"])).astype(np.float32)
    return Skeleton(torch.from_numpy(joints), torch.from_numpy(camera))


class SkeletonStore:
    def __init__(self, source: VideoInputs, directory: Path | None = None):
        self.directory = (
            directory if directory is not None else source.inputs.parent / VERSION
        ).resolve(strict=True)
        manifest = FileRef(self.directory / "manifest.json", MANIFEST_SHA).read_json()
        self.records = {r["file"]: r for r in manifest["examples"]}
        if (
            manifest["version"] != VERSION
            or manifest["inputs_sha256"] != INPUT_SHA
            or set(self.records) != {r["file"] for r in source.rows}
        ):
            raise ValueError("Incompatible skeleton manifest")

    def read(self, row: Row, table: Arrays) -> Skeleton:
        record = self.records[row["file"]]
        path = FileRef.from_manifest(
            self.directory, dict(path=record["file"], sha256=record["sha256"])
        ).verify()
        with np.load(path, allow_pickle=False) as z:
            if (
                str(z["version"]) != VERSION
                or json.loads(str(z["source_sha256"])) != record["source_sha256"]
                or record["source_sha256"]["input"] != row["sha256"]
                or not np.array_equal(z["frame"], table["frame"])
            ):
                raise ValueError("Stale skeleton or timetable")
            uv, score, valid = z["uv"], z["score"], z["valid"]
        if row["frames"] != len(table["frame"]):
            raise ValueError("Invalid skeleton measurements")
        return checked(table, uv, score, valid)
