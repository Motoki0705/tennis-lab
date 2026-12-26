"""Pinned E026 tables. The JPEG shards stay in the Web ball dataset."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import FileRef

from ..features.inputs import Row
from ..generate_dataset.dataset import example_name
from ..generate_dataset.inputs import IMAGE_SIZE, Arrays
from ..models.transformer import FeatureGrid
from ..skeleton.store import Skeleton
from ..training.web_2d import WebExample

VERSION = "web-fixed34-v1"
FEATURES = "web34-vjepa21-g-v1"
MANIFEST_SHA = "ee2dc5eda2b3e56271b4898abfc60c9a2583ee84d7c656348aed9e459980dc68"
JPEG_SIZE = (1280, 720)
MIN_SCORE = 0.15  # The same joint threshold as the E009 match skeletons.


class WebInputs:
    """Same reading interface as VideoInputs, for train and val only.

    Training needs the tables alone. Only extraction passes images, the
    directory that holds shards/ (data/ball_detection/web).
    """

    def __init__(
        self,
        directory: Path,
        images: Path | None = None,
        *,
        digest: str = MANIFEST_SHA,
    ):
        self.directory = directory.resolve(strict=True)
        self.images = None if images is None else images.resolve(strict=True)
        self.manifest_sha = digest
        self.version = VERSION
        manifest = FileRef(self.directory / "manifest.json", digest).read_json()
        self.rows: list[Row] = manifest["examples"]
        videos: dict[str, str] = {}
        if (
            manifest["schema_version"] != 1
            or manifest["version"] != VERSION
            or len({r["clip"] for r in self.rows}) != len(self.rows)
            or any(
                r["split"] not in ("train", "val")
                or r["file"] != example_name(r["clip"], r["camera"])
                or videos.setdefault(r["video_key"], r["split"]) != r["split"]
                for r in self.rows
            )
        ):
            raise ValueError("Incompatible Web manifest or a video crosses splits")

    def split(self, name: str) -> list[Row]:
        return [r for r in self.rows if r["split"] == name]

    def video(self, row: Row) -> FileRef:
        if self.images is None:
            raise ValueError("Decoding requires the Web image shards")
        return FileRef.from_manifest(
            self.images, dict(path=row["media"], sha256=row["media_sha256"])
        )

    def read(self, row: Row) -> Arrays:
        ref = FileRef(self.directory / row["file"], row["sha256"])
        with np.load(ref.verify(), allow_pickle=False) as archive:
            table = dict(archive)
        check(table, row)
        return table

    def decode(self, row: Row, table: Arrays) -> NDArray[np.uint8]:
        """RGB at 30 Hz, resized like the match video. No video re-encoding."""
        data = self.video(row).verify().read_bytes()
        frames = np.empty((row["frames"], *IMAGE_SIZE[::-1], 3), dtype=np.uint8)
        previous = -1
        for i, (start, size) in enumerate(table["jpeg"].tolist()):
            if start == previous:  # The same source frame at a lower native rate.
                frames[i] = frames[i - 1]
                continue
            payload = np.frombuffer(data, np.uint8, size, start)
            bgr = cv2.imdecode(payload, cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape != (*JPEG_SIZE[::-1], 3):
                raise ValueError(f"{row['clip']}: invalid JPEG at time {i}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames[i] = cv2.resize(rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
            previous = start
        return frames

    def example(self, row: Row, table: Arrays, features: FeatureGrid) -> WebExample:
        joints = np.concatenate(
            (table["uv"], table["score"][..., None], table["valid"][..., None]), -1
        )
        camera = np.column_stack((table["K"], table["R"], table["t"]))
        slots = table["player_slots"].tolist()
        return WebExample(
            row["clip"],
            row["split"],
            features,
            Skeleton(
                torch.from_numpy(joints.astype(np.float32)),
                torch.from_numpy(camera.astype(np.float32)),
            ),
            torch.from_numpy(table["ball"]),
            (slots[0], slots[1], slots[2], slots[3]),
        )


def check(table: Arrays, row: Row) -> None:
    f = row["frames"]
    uv, score, valid = table["uv"], table["score"], table["valid"]
    ball, slots, hidden = table["ball"], table["player_slots"], table["hidden"]
    if (
        table["frame"].shape != (f,)
        or table["pts"].shape != (f,)
        or uv.shape != (f, 4, 17, 2)
        or uv.dtype != np.float32
        or score.shape != uv.shape[:-1]
        or score.dtype != np.float32
        or valid.shape != uv.shape[:-1]
        or valid.dtype != bool
        or not np.isfinite(uv).all()
        or np.any(uv[~valid])
        or np.any(score[~valid])
        or np.any((score[valid] < MIN_SCORE) | (score[valid] > 1))
        or slots.shape != (4,)
        or slots.dtype != bool
        or valid[:, ~slots].any()
        or slots.sum() != row["players"]
        or ball.shape != (f, 4)
        or ball.dtype != np.float32
        or not np.isfinite(ball).all()
        # Reviewed annotations have no recorded confidence. Their weight is one.
        or not np.isin(ball[:, 2:], [0, 1]).all()
        or np.any(ball[:, 2] != ball[:, 3])
        or np.any(ball[ball[:, 3] == 0])
        or hidden.shape != (f,)
        or hidden.dtype != bool
        or hidden.any() != (row["split"] == "val")
        or table["jpeg"].shape != (f, 2)
        or table["half_turn"]
    ):
        raise ValueError(f"{row['clip']}: invalid Web observations")
