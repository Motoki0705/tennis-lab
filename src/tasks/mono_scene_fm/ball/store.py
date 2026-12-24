"""Read pinned per-view arrays. Only the E016 reference can select AI annotations."""

import os
from pathlib import Path

import numpy as np
import torch

from src.tennis_scene.analytics.ingest.input_files import FileRef, sha256_value

from ..features.inputs import INPUT_SHA, Row, VideoInputs
from ..generate_dataset.inputs import IMAGE_SIZE, Arrays

VERSION = "m001-ball-i935-v1"
CHECKPOINT = "37f4c59aead00062829280ad591b3874886978891104a290f704a2c33c3c1b36"
THRESHOLD = 0.5
MANIFEST_SHA = "bb3a5232a29ddf602a8fef2d8f966c09087fba212e235b22f84d48f4d5740e1a"


DP_VERSION = "m001-ball-a1024dp-v1"
DP_CONFIG = "3586483dd74f78f6204d167d54ed998d769d9a708744a6011d64396fea006e4c"

AI_VERSION = "m001-ball-ai2d-v1"
AI_SHA = "b39fa79c8af44c7fa38c8fbe4e1ee2abd4d05b15224edd9a45a0f4bd1f21f13f"


BALL_VERSIONS = {"e016-vjepa-fm-ai2d": AI_VERSION, "e020-vjepa-a1024": DP_VERSION}


def manifest_sha(version: str | None) -> str:
    if version is None:
        return MANIFEST_SHA
    if version == DP_VERSION:
        # The complete manifest is pinned once, after extracting train.
        digest: str = sha256_value(
            os.environ.get("E020_BALL_SHA256"), "E020_BALL_SHA256"
        )
        return digest
    if version != AI_VERSION:
        raise ValueError("Unknown ball input version")
    return AI_SHA


class BallStore:
    min_score = THRESHOLD

    def __init__(
        self,
        source: VideoInputs,
        directory: Path | None = None,
        *,
        version: str | None = None,
        val_only: bool = False,
    ):
        if val_only and version != DP_VERSION:
            raise ValueError("Only the E020 audit accepts a val subset")
        self.digest = manifest_sha(version)
        self.directory = (
            directory or source.inputs.parent / (version or VERSION)
        ).resolve(strict=True)
        manifest = FileRef(self.directory / "manifest.json", self.digest).read_json()
        rows = manifest["examples"]
        expected = [r for r in source.rows if not val_only or r["split"] == "val"]
        if (
            manifest["version"] != (version or VERSION)
            or (version is None and manifest["checkpoint_sha256"] != CHECKPOINT)
            or manifest["inputs_sha256"] != INPUT_SHA
            or [r["file"] for r in rows] != [r["file"] for r in expected]
        ):
            raise ValueError("Incompatible ball manifest")
        if version == DP_VERSION:
            from .hires_seed import SEED_SHA

            if (
                manifest["checkpoint_sha256"] != CHECKPOINT
                or manifest["config_sha256"] != DP_CONFIG
                or manifest["seed_sha256"] != SEED_SHA
                or manifest["val_only"] is not val_only
                or {p.name for p in self.directory.iterdir()}
                != {"manifest.json", *(r["file"] for r in rows)}
            ):
                raise ValueError("Incompatible E020 manifest or files")
            for record, row in zip(rows, expected, strict=True):
                sha256_value(record["detection_sha256"], "source NPZ")
                if (
                    record["video_sha256"] != source.video(row).sha256
                    or record["input_sha256"] != row["sha256"]
                ):
                    raise ValueError("E020 source mismatch")
            # The DP path already decides presence, including weak detections.
            self.min_score = 0.0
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
            or np.any(points[points[:, 3] == 1, 2] < self.min_score)
            or np.any(points[:, 2] > 1)
            or np.any(points[:, :2] < -0.5)
            or np.any(points[:, :2] >= IMAGE_SIZE)
        ):
            raise ValueError("Invalid ball measurements")
        return torch.from_numpy(points)
