"""Small subset of the adopted export. Do not unpack mesh vertices."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.annotation import (
    AnnotatedEvent,
    decode_annotation_events,
)
from src.tennis_scene.analytics.ingest.input_files import FileRef
from src.tennis_scene.ball_event_schema import validate_ball_event_columns
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor

from .inputs import CAMERAS, SOURCE_SIZE, STEP, TIME_BASE, Arrays
from .source import Clip


@dataclass(frozen=True)
class Scene:
    clip: Clip
    arrays: Arrays
    events: tuple[AnnotatedEvent, ...]
    body_camera: NDArray[np.int8]
    scale: NDArray[np.float32]
    hashes: dict[str, str]


def _observations(archive: FileRef, count: int) -> Arrays:
    shapes = {
        "ball_3d": (count, 3),
        "ball_3d_valid": (count,),
        "ball_vis": (4, count),
        "ball_uv": (4, count, 2),
        "player_position": (4, count, 3),
        "player_yaw": (4, count),
        "smpl_global_orient": (4, count, 3),
        "smpl_body_pose": (4, count, 63),
        "player_smpl_valid": (4, count),
        "smpl_betas": (4, 10),
        "player_kp_3d": (4, count, 17, 3),
        "player_kp_3d_vis": (4, count, 17),
        "human_kp_2d": (4, 4, count, 17, 2),
        "human_kp_vis": (4, 4, count, 17),
        "player_track_ids": (4,),
    }
    masks = {"ball_3d_valid", "ball_vis", "player_smpl_valid", "player_kp_3d_vis"}
    with np.load(archive.verify(), allow_pickle=False) as data:
        if (
            data["num_frames"] != count
            or data["fps"] != TIME_BASE / STEP
            or (data["width"], data["height"]) != SOURCE_SIZE
        ):
            raise ValueError(f"{archive.path}: mismatched scene timeline")
        arrays = {key: data[key] for key in shapes}
        arrays.update(
            {key: data[key] for key in data.files if key.startswith("ball_event_")}
        )
    for key, shape in shapes.items():
        dtype = (
            np.bool_
            if key in masks
            else (np.int32 if key == "player_track_ids" else np.float32)
        )
        if arrays[key].shape != shape or arrays[key].dtype != dtype:
            raise ValueError(f"{archive.path}: invalid {key} shape or dtype")
    if not arrays["ball_3d_valid"].all() or not np.isfinite(arrays["ball_3d"]).all():
        raise ValueError(f"{archive.path}: incomplete ball teacher")
    return arrays


def read_scene(clip: Clip) -> Scene:
    index, metadata = clip.index, clip.metadata
    export = index["exports"]["scene"]
    if export["inputs"]["event_detection"] != index["artifacts"]["event_detection"]:
        raise ValueError(f"{clip.name}: stale event component")
    hashes = dict(clip.hashes)

    def component(node: str) -> dict[str, Any]:
        ref = index["artifacts"][node]
        hashes[f"clips/{clip.name}/scene/{ref['path']}"] = ref["sha256"]
        descriptor = read_component_descriptor(
            clip.root, ref, node=node, source_sha256=index["source_sha256"]
        )
        payload: dict[str, Any] = descriptor["payload"]
        return payload

    archive = FileRef.from_manifest(clip.root, export["files"]["scene"])
    hashes[f"clips/{clip.name}/scene/{export['files']['scene']['path']}"] = (
        archive.sha256
    )
    data = _observations(archive, clip.count)
    labels = {
        key: value for key, value in data.items() if key.startswith("ball_event_")
    }
    validate_ball_event_columns(metadata, clip.count, labels, version=5)
    event_component = component("event_detection")
    if metadata["ball_events"] != event_component["metadata"]["ball_events"]:
        raise ValueError(f"{clip.name}: different event labels")
    events = decode_annotation_events(
        labels, metadata["ball_events"], event_component["event_evidence"], clip.count
    )
    selections = component("body_view_selection")["selections"]
    views = {row["person_id"]: CAMERAS.index(row["camera_id"]) for row in selections}
    ids = data["player_track_ids"].tolist()
    if (
        len(selections) != 4
        or len(set(ids)) != 4
        or set(ids) != set(views)
        or ids != metadata["track_ids"]
        or min(ids) < 0
    ):
        raise ValueError(f"{clip.name}: body view and track IDs disagree")
    scale = [metadata["body_placement"]["players"][str(i)]["scale"] for i in ids]
    if (
        any(type(s) not in (int, float) or not np.isfinite(s) or s <= 0 for s in scale)
        or not np.isfinite(data["smpl_betas"]).all()
    ):
        raise ValueError(f"{clip.name}: invalid scale or betas")
    return Scene(
        clip,
        data,
        events,
        np.array([views[i] for i in ids], np.int8),
        np.array(scale, np.float32),
        hashes,
    )
