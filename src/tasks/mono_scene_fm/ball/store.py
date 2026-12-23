"""Read pinned per-view arrays. Only the E016 reference can select AI annotations."""

from pathlib import Path

import numpy as np
import torch

from src.tennis_scene.analytics.ingest.input_files import FileRef

from ..features.inputs import INPUT_SHA, Row, VideoInputs
from ..generate_dataset.inputs import IMAGE_SIZE, Arrays

VERSION = "m001-ball-i935-v1"
CHECKPOINT = "37f4c59aead00062829280ad591b3874886978891104a290f704a2c33c3c1b36"
THRESHOLD = 0.5
MANIFEST_SHA = "bb3a5232a29ddf602a8fef2d8f966c09087fba212e235b22f84d48f4d5740e1a"


AI_VERSION = "m001-ball-ai2d-v1"
AI_SHA = "b39fa79c8af44c7fa38c8fbe4e1ee2abd4d05b15224edd9a45a0f4bd1f21f13f"


def manifest_sha(version: str | None) -> str:
    if version is None:
        return MANIFEST_SHA
    if version != AI_VERSION:
        raise ValueError("Unknown ball input version")
    return AI_SHA


class BallStore:
    def __init__(
        self,
        source: VideoInputs,
        directory: Path | None = None,
        *,
        version: str | None = None,
    ):
        digest = manifest_sha(version)
        self.directory = (
            directory or source.inputs.parent / (version or VERSION)
        ).resolve(strict=True)
        manifest = FileRef(self.directory / "manifest.json", digest).read_json()
        rows = manifest["examples"]
        if (
            manifest["version"] != (version or VERSION)
            or (version is None and manifest["checkpoint_sha256"] != CHECKPOINT)
            or manifest["inputs_sha256"] != INPUT_SHA
            or [r["file"] for r in rows] != [r["file"] for r in source.rows]
        ):
            raise ValueError("Incompatible ball manifest")
        self.records = {r["file"]: r for r in rows}

    def read(self, row: Row, table: Arrays) -> torch.Tensor:
        record = self.records[row["file"]]
        ref = FileRef.from_manifest(
            self.directory, dict(path=row["file"], sha256=record["sha256"])
        )
        with np.load(ref.verify(), allow_pickle=False) as data:
            if (
                record["input_sha256"] != row["sha256"]
                or not np.array_equal(data["frame"], table["frame"])
                or not np.array_equal(data["pts"], table["pts"])
            ):
                raise ValueError("Ball input or timeline mismatch")
            points = data["points"]
        if (
            points.shape != (row["frames"], 4)
            or points.dtype != np.float32
            or not np.isfinite(points).all()
            or not np.isin(points[:, 3], [0, 1]).all()
            or np.any(points[points[:, 3] == 0])
            or np.any(points[points[:, 3] == 1, 2] < THRESHOLD)
            or np.any(points[:, 2] > 1)
            or np.any(points[:, :2] < -0.5)
            or np.any(points[:, :2] >= IMAGE_SIZE)
        ):
            raise ValueError("Invalid ball measurements")
        return torch.from_numpy(points)
