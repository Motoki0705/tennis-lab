"""Replay annotation triangulation on the native pixels frozen with Meiji V6."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.pipeline.components.ball.annotation_triangulation import (
    ANNOTATION_GEOMETRY_POLICY,
    triangulate_annotation_positions,
)
from src.tennis_scene.pipeline.components.ball.ball_reconstruction import (
    BallReconstructionResult,
)
from src.tennis_scene.pipeline.storage.codec import unpack_value
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.utils.geometry.keypoints import normalize_keypoints
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.inference_benchmark_inputs import read_pinned_json


@dataclass(frozen=True, slots=True)
class BallFitInput:
    """Calibrated per-view observations with the original in-frame mask."""

    camera_ids: tuple[str, ...]
    cameras: tuple[PinholeCamera, ...]
    image_size: tuple[int, int]
    uv_px: NDArray[np.float32]
    usable: NDArray[np.bool_]

    def __post_init__(self) -> None:
        if (
            len(self.camera_ids) < 2
            or len(set(self.camera_ids)) != len(self.camera_ids)
            or tuple(camera.camera_id for camera in self.cameras) != self.camera_ids
            or min(self.image_size) <= 0
            or self.usable.ndim != 2
            or self.usable.shape[0] != len(self.camera_ids)
            or self.usable.dtype != np.bool_
            or self.uv_px.shape != (*self.usable.shape, 2)
            or self.uv_px.dtype != np.float32
            or not np.isfinite(self.uv_px[self.usable]).all()
        ):
            raise ValueError("Invalid native ball pixels, availability or calibrated camera axis")

    def fit(
        self,
        pixels: NDArray[np.floating[Any]],
        available: NDArray[np.bool_],
    ) -> BallReconstructionResult:
        """Use the supplied positive observations and apply the native image bounds."""
        if (
            pixels.shape != self.uv_px.shape
            or not np.issubdtype(pixels.dtype, np.floating)
            or available.shape != self.usable.shape
            or available.dtype != np.bool_
            or not np.isfinite(pixels[available]).all()
        ):
            raise ValueError("Expected finite supplied pixels on the fixed camera/frame axis")
        in_frame = ((pixels >= 0) & (pixels < self.image_size)).all(axis=-1)
        used = available & in_frame
        prepared = np.where(used[..., None], pixels, 0).astype(np.float32)
        return triangulate_annotation_positions(prepared, used, self.cameras)


def _release_path(root: Path, path: str) -> Path:
    resolved = (root / path).resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise ValueError("Ball input path escapes the pinned release")
    return resolved


def read_ball_fit_input(root: Path, row: Mapping[str, Any]) -> BallFitInput:
    """Open only the captured native ball pixels, mask and aligned cameras."""
    root = root.resolve(strict=True)
    index_ref = row["scene"]
    index_path = _release_path(root, index_ref["path"])
    index = read_pinned_json(index_path, index_ref["sha256"])
    clip_ref = row["clip_json"]
    clip = read_pinned_json(_release_path(root, clip_ref["path"]), clip_ref["sha256"])
    node = "multiview_scene_inputs"
    ref = row[node]
    source = index_ref["source_sha256"]
    if (
        index["source_sha256"] != source
        or index["source"]["clip_id"] != row["clip_id"]
        or index["artifacts"][node] != ref
        or (ref["schema"], ref["version"]) != (node, 1)
        or (clip["clip_id"], clip["num_frames"], clip["fps"])
        != (row["clip_id"], row["frames"], row["fps"])
        or tuple(camera["camera_id"] for camera in row["cameras"])
        != tuple(clip["camera_ids"])
    ):
        raise ValueError(f"{row['clip_id']}: native ball inputs differ from the release timeline")
    descriptor = read_component_descriptor(
        index_path.parent, ref, node=node, source_sha256=source
    )
    payload = descriptor["payload"]
    stage = (index_path.parent / ref["path"]).resolve().parent
    geometry = payload["alignment"]["geometry"]
    external = payload["pins"]["external_ball"]
    if (
        descriptor["status"] != "complete"
        or descriptor["execution_key"] != ref["execution_key"]
        or external["triangulation"] != ANNOTATION_GEOMETRY_POLICY
        or external["camera_geometry"] != payload["pins"]["alignment"]
        or tuple(geometry["camera_ids"]) != tuple(clip["camera_ids"])
        or tuple(geometry["view_half_turns"])
        != tuple(external["geometry_provenance"]["view_half_turns"])
    ):
        raise ValueError(f"{row['clip_id']}: ball input or aligned camera provenance differs")
    arrays = descriptor["arrays"]
    camera_rows = unpack_value(geometry["cameras"], stage, arrays)
    # These arrays are small and can be kept for every clip in one condition.
    # Copy them so the archive reader's memory maps can close after each load.
    cameras = tuple(
        PinholeCamera(
            camera["camera_id"],
            np.array(camera["intrinsic"], copy=True),
            np.array(camera["rotation"], copy=True),
            np.array(camera["translation"], copy=True),
        )
        for camera in camera_rows
    )
    uv, usable = (
        np.array(unpack_value(payload["ball"][key], stage, arrays), copy=True)
        for key in ("uv_px", "visibility")
    )
    if usable.shape != (len(camera_rows), row["frames"]):
        raise ValueError(f"{row['clip_id']}: native ball observation length differs")
    return BallFitInput(
        tuple(clip["camera_ids"]),
        cameras,
        (clip["width"], clip["height"]),
        uv,
        usable,
    )


def ball_fit_hashes(
    result: BallReconstructionResult, image_size: tuple[int, int]
) -> dict[str, str]:
    """Hash the same NPY values the release uses for its ball parity check."""
    trajectory = result.trajectory
    arrays = {
        "ball_uv": normalize_keypoints(result.uv_px, *image_size),
        "ball_vis": result.visibility,
        "ball_3d": trajectory.positions,
        "ball_3d_valid": trajectory.valid,
        "ball_rejection_code": trajectory.reasons,
    }
    hashes = {}
    for key, array in arrays.items():
        stream = BytesIO()
        np.save(stream, array, allow_pickle=False)
        hashes[key] = sha256(stream.getvalue()).hexdigest()
    return hashes
