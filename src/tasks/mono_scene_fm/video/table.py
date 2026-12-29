"""CPU: the 30 Hz model input of one video, from its calibration and detections.

The rules are those of the match_001 inputs, with ``per_side`` players on each side.
Nothing is filled in: a time without a detection stays invalid.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple, cast

import numpy as np
import torch

from src.tennis_scene.analytics.ingest.input_files import (
    FileRef,
    file_sha256,
    json_object,
)
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json

from ..features.inputs import Row
from ..generate_dataset.inputs import IMAGE_SIZE, Arrays
from ..models.transformer import PlayerSlots
from ..multiview.ball2d import METHODS, ball_points
from ..skeleton.build import observe
from ..skeleton.store import Skeleton, checked
from ..skeleton.tracks import View
from .observe import CAMERA, NAME, read_ball
from .source import Video

INPUTS = "inputs.npz"


def calibration(court: Row) -> Arrays:
    """The accepted camera at 768x448, half-pixel convention."""
    if not court["accepted"]:
        raise ValueError(f"The calibration missed a limit: {court['checks']}")
    camera = PinholeCamera(CAMERA, *(np.array(court["camera"][k]) for k in "KRt"))
    if camera.center[1] >= 0:
        raise ValueError("Expected a camera on the near side")
    scale = np.divide(IMAGE_SIZE, court["size"])
    affine = np.diag([*scale, 1.0])
    affine[:2, 2] = (scale - 1) * 0.5
    return dict(
        K=affine @ camera.intrinsic,
        R=camera.rotation,
        t=camera.translation,
        camera_side=np.array(-1, np.int8),
        half_turn=np.array(False),
    )


def prepared(directory: Path) -> tuple[Video, Arrays]:
    """The video, and its 30 Hz times with the camera. No detection takes part."""
    video = Video(directory)
    court = json_object((directory / "court.json").read_bytes(), "court")
    if court["source_sha256"] != video.record["source_sha256"]:
        raise ValueError("The calibration belongs to another video")
    return video, video.timetable() | calibration(court)


class SceneInputs(NamedTuple):
    table: Arrays
    pose: Skeleton
    balls: Mapping[str, torch.Tensor]  # i935 for the models, a1024 for post2
    player_slots: PlayerSlots


def build(directory: Path, observed: Path, aflink: Path, *, per_side: int = 1) -> Row:
    """Write inputs.npz and inputs.json into the prepared directory."""
    video, table = prepared(directory)
    index = observed / "observations" / NAME / "scene.json"
    scene = FileRef(index, file_sha256(index))
    if scene.read_json()["source"]["videos"][0]["sha256"] != video.file.sha256:
        raise ValueError("The observations belong to another video")
    hashes = dict(video=video.file.sha256)
    view = View(scene, CAMERA, hashes, fps=float(video.fps))
    people, choices = observe(view, table, aflink, per_side=per_side)
    if choices.get("undetected_sides"):
        raise ValueError(f"No player found on side {choices['undetected_sides']}")
    found = read_ball(video, observed / "ball.npz")
    balls = {f"ball_{m}": ball_points(found, table["frame"], m) for m in METHODS}
    path = directory / INPUTS
    np.savez_compressed(path, **(table | balls | people))
    record: Row = dict(
        schema_version=1,
        video_sha256=video.file.sha256,
        sha256=file_sha256(path),
        frames=len(table["k"]),
        choices=choices,
        source_sha256=view.hashes,
        ball_file_sha256=file_sha256(observed / "ball.npz"),
        ball_share={m: float(balls[f"ball_{m}"][:, 3].mean()) for m in METHODS},
    )
    save_json(record, directory / "inputs.json")
    read_inputs(directory)
    return record


def read_inputs(directory: Path) -> SceneInputs:
    record = json_object((directory / "inputs.json").read_bytes(), "inputs")
    with np.load(FileRef(directory / INPUTS, record["sha256"]).verify()) as archive:
        data = dict(archive)
    slots = data["player_slots"]
    if slots.shape != (4,) or slots.dtype != bool or data["valid"][:, ~slots].any():
        raise ValueError("Invalid player slots")
    return SceneInputs(
        data,
        checked(data, data["uv"], data["score"], data["valid"]),
        {m: torch.from_numpy(data[f"ball_{m}"]) for m in METHODS},
        cast(PlayerSlots, tuple(slots.tolist())),
    )
