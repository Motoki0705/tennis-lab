"""Stable, source-local image identities shared by pose publication and review."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from src.tasks.ball_detection.data.datasets.integrity import file_hash
from src.tasks.ball_detection.data.datasets.reader import BallDataset, CameraClip
from src.tasks.base.annotation.contracts import content_digest


def dataset_binding(dataset: BallDataset) -> dict[str, str]:
    return {"name": dataset.dataset, "digest": dataset.digest}


def check_binding(dataset: BallDataset, binding: dict[str, str]) -> None:
    # The Web root grows in place. Its digest records provenance, while
    # verify_clip checks the referenced clip whenever observations are loaded.
    if (
        binding["name"] != dataset.dataset
        or not re.fullmatch(r"[0-9a-f]{64}", binding["digest"])
        or (dataset.dataset != "web" and binding["digest"] != dataset.digest)
    ):
        raise ValueError("Pose dataset does not match selected images")


def open_images(data_root: Path, binding: dict[str, str]) -> BallDataset:
    name = binding["name"]
    if name not in ("web", "tracknet", "meiji"):
        raise ValueError("Unknown pose image dataset")
    path = data_root / "ball_detection" / name
    if not path.resolve().is_relative_to(data_root.resolve()):
        raise ValueError("Images outside data root")
    return BallDataset(path, name)


def clip_identity(clip: CameraClip) -> dict[str, Any]:
    meta = clip.metadata
    return {
        "clip_id": meta.clip_id,
        "source": meta.dataset,
        "split": clip.split,
        "camera_id": meta.camera_id,
        "frame_count": len(clip),
        "width": meta.image_size[0],
        "height": meta.image_size[1],
        "native_size": list(meta.native_size),
        "fps": str(clip.fps),
        "time_base": str(clip.time_base),
        "media_sha256": meta.media_sha256,
        "annotation_sha256": meta.annotation_sha256,
        "shard_sha256": clip.shard_sha256,
        "frames_sha256": content_digest(
            [
                (
                    s.frame_index,
                    s.pts,
                    s.is_target,
                    s.annotated,
                    len(s.balls),
                    s.image.offset,
                    s.image.length,
                )
                for s in clip
            ]
        ),
    }


def verify_clip(clip: CameraClip, entry: dict[str, Any]) -> None:
    for name, value in clip_identity(clip).items():
        if entry[name] != value:
            raise ValueError(
                f"{clip.metadata.clip_id}: frame correspondence mismatch for {name}"
            )
    if file_hash(clip[0].image.path)[2] != clip.shard_sha256:
        raise ValueError(f"{clip.metadata.clip_id}: different JPEG bytes")


def check_timeline(arrays: dict[str, Any], clip: CameraClip) -> None:
    for name, expected in (
        ("frame_index", np.arange(len(clip))),
        ("pts", [row.pts for row in clip.rows]),
    ):
        if arrays[name].dtype.kind not in "iu" or not np.array_equal(
            arrays[name], expected
        ):
            raise ValueError(
                f"Observation frame/PTS time axes differ from images: {name}"
            )
