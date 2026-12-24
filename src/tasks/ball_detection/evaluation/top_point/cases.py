"""Pinned match_001 views, their 30 Hz source frames and observed ball points.

The 30 Hz axis is read from the #4891 input table, which also selected the
frames behind the saved V-JEPA features. It is not every second source frame:
the source is 59.94 fps, so the nearest frame becomes odd after about 8 s.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.tasks.ball_detection.data.datasets.contracts import (
    CLIP_MODEL,
    MeijiClip,
    MeijiFrame,
)
from src.tasks.ball_detection.data.datasets.integrity import Inventory, parse_json
from src.tasks.ball_detection.data.datasets.reader import (
    CLIPS_FILE,
    SPLITS_FILE,
    Splits,
)
from src.tasks.ball_detection.data.datasets.rows import (
    check_frames,
    json_lines,
    read_frames,
)
from src.tasks.ball_detection.evaluation.holdout_metrics import wrist_distances
from src.tennis_scene.analytics.ingest.input_files import FileRef
from src.utils.schema.player import COCO_KP_IDX

SOURCE_SIZE = (1920, 1080)
TABLE_SIZE = (768, 448)  # Pixel space of the camera matrices in the input table.
RECORDING = "match_001"
NEAR_WRIST_PX = 100.0  # The holdout protocol of #934.
WRISTS = [COCO_KP_IDX["left_wrist"], COCO_KP_IDX["right_wrist"]]
Key = tuple[str, str]
CaseSplit = Literal["train", "val"]  # The final test is never opened here.
Labels: TypeAlias = NDArray[np.str_]


@dataclass(frozen=True)
class Pins:
    """Content identities of the evaluation inputs."""

    dataset_digest: str
    timeline_sha256: str
    teacher_sha256: str
    audit_sha256: str
    views: tuple[int, int]  # train, val

    def views_in(self, split: CaseSplit) -> int:
        return self.views[("train", "val").index(split)]


MATCH_001 = Pins(
    dataset_digest="d05b23362a95ee9e5f8fc18bd8a9822200820d1d5a9edd3a1c817b5fb55b3332",
    timeline_sha256="d6f4cc42f615cefcb6f282bc90c4bfb7e504b6cfff7ff9cabfc0b10f85a863ea",
    teacher_sha256="9ad169a39899aff4d59b555ebf433364e354fc9b167817829e1be02b553b1cbb",
    audit_sha256="f5b09fd18637d36271af4724737faffbe7affae998556e2da2702a0e652955f8",
    views=(176, 44),
)


@dataclass(frozen=True)
class Case:
    """One camera view. Arrays share the 30 Hz axis; xy is NaN unless observed."""

    clip: str
    camera: str
    frame: NDArray[np.int64]
    xy: NDArray[np.float64]
    media_sha256: str
    num_frames: int
    fps: float

    @property
    def key(self) -> Key:
        return self.clip, self.camera

    @property
    def observed(self) -> NDArray[np.bool_]:
        return np.isfinite(self.xy).all(axis=1)


def _table(timeline: Path, row: dict[str, Any]) -> dict[str, NDArray[Any]]:
    path = FileRef.from_manifest(
        timeline, dict(path=row["file"], sha256=row["sha256"])
    ).verify()
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def _case(inventory: Inventory, timeline: Path, clip: MeijiClip, row: dict[str, Any]) -> Case:
    table = _table(timeline, row)
    frame = table["frame"].astype(np.int64)
    records = read_frames(clip, inventory.read(clip.annotation))
    check_frames(clip, records)
    if (
        clip.native_size != SOURCE_SIZE
        or int(table["num_frames"]) != clip.frame_count
        or len(frame) != row["frames"]
        or np.any(np.diff(frame) <= 0)
        or not 0 <= frame[0] <= frame[-1] < clip.frame_count
        or not np.array_equal([records[i].pts for i in frame], table["pts"])
    ):
        raise ValueError(f"{clip.clip_id}: annotation and 30 Hz input table disagree")
    xy: NDArray[np.float64] = np.full((len(frame), 2), np.nan)
    for k, index in enumerate(frame):
        record = records[index]
        if not isinstance(record, MeijiFrame):
            raise ValueError(f"{clip.clip_id}: expected Meiji annotation rows")
        if record.point.kind == "observed":
            if record.point.xy_native is None:
                raise ValueError(f"{clip.clip_id}:{index}: observed point has no position")
            xy[k] = record.point.xy_native
    return Case(
        row["clip"], row["camera"], frame, xy,
        clip.media_sha256, clip.frame_count, float(Fraction(clip.fps)),
    )


def load_cases(
    dataset: Path, timeline: Path, split: CaseSplit, *, pins: Pins = MATCH_001
) -> tuple[Case, ...]:
    """Read only the requested views.

    ``BallDataset`` decodes the event annotations of every clip, including the
    test clips, when it opens. The inventory gives the same digest and per-file
    checks without touching any of them.
    """
    inventory = Inventory(dataset, pins.dataset_digest)
    splits = Splits.model_validate(parse_json(inventory.read(SPLITS_FILE))).by_clip()
    clips = {
        row["clip_id"]: row for row in json_lines(inventory.read(CLIPS_FILE))
    }
    manifest = FileRef(timeline / "manifest.json", pins.timeline_sha256).read_json()
    cases = []
    for row in manifest["examples"]:
        if row["split"] != split:
            continue
        clip_id = f"meiji/{RECORDING}/{row['clip']}/{row['camera']}"
        if splits[clip_id] != split:
            raise ValueError(f"{clip_id}: not in the {split} split of the ball dataset")
        clip = CLIP_MODEL.validate_python(clips[clip_id])
        if not isinstance(clip, MeijiClip):
            raise ValueError(f"{clip_id}: expected a Meiji camera clip")
        cases.append(_case(inventory, timeline, clip, row))
    if len({case.key for case in cases}) != len(cases) or len(cases) != pins.views_in(split):
        raise ValueError(f"Expected {pins.views_in(split)} {split} views, found {len(cases)}")
    return tuple(cases)


def load_strata(
    teacher: Path, timeline: Path, cases: tuple[Case, ...], *, pins: Pins = MATCH_001
) -> dict[Key, dict[str, Labels]]:
    """Court half and wrist proximity from the published 3D scene of #4891.

    Both derive from the external annotation and the reconstructed players, not
    from any detector scored here. Frames outside a rally interval have no
    trusted 3D ball and stay ``unknown``; so do frames without a visible wrist.
    """
    rows = {
        (row["clip"], row["camera"]): row
        for row in FileRef(teacher / "manifest.json", pins.teacher_sha256).read_json()["examples"]
    }
    tables = {
        (row["clip"], row["camera"]): row
        for row in FileRef(timeline / "manifest.json", pins.timeline_sha256).read_json()["examples"]
    }
    result = {}
    for case in cases:
        scene, table = _table(teacher, rows[case.key]), _table(timeline, tables[case.key])
        if not np.array_equal(scene["frame"], case.frame):
            raise ValueError(f"{case.key}: 3D scene has another 30 Hz axis")
        # Canonical world: the viewing camera is always on the negative Y side.
        half = np.where(scene["ball_3d"][:, 1] < 0, "near", "far")
        half = np.where(scene["ball_weight"] > 0, half, "unknown")
        joints = scene["player_kp_3d"][:, :, WRISTS].reshape(len(case.frame), -1, 3)
        local = joints @ table["R"].T + table["t"]
        front = local[..., 2] > 0
        visible = scene["player_kp_3d_vis"][:, :, WRISTS].reshape(front.shape) & front
        image = local @ table["K"].T
        depth = np.where(front, image[..., 2], 1.0)
        scale = np.divide(TABLE_SIZE, SOURCE_SIZE)
        wrists = (image[..., :2] / depth[..., None] + 0.5) / scale - 0.5
        distance = wrist_distances(
            case.xy.astype(np.float32), wrists.astype(np.float32), visible
        )
        wrist = np.where(distance <= NEAR_WRIST_PX, "near_wrist", "flight")
        result[case.key] = dict(
            court_half=half, wrist=np.where(np.isnan(distance), "unknown", wrist)
        )
    return result


@dataclass(frozen=True)
class AuditPoints:
    """Visually confirmed positions placed on the 30 Hz axis of their views."""

    index: dict[Key, NDArray[np.int64]]
    xy: dict[Key, NDArray[np.float64]]
    total: int
    off_grid: int


def load_audit(
    directory: Path, cases: tuple[Case, ...], *, pins: Pins = MATCH_001
) -> AuditPoints:
    """Read the #2741 visual audit of the evaluated clips only."""
    manifest = FileRef(directory / "audit-reference-manifest.json", pins.audit_sha256).read_json()
    by_clip: dict[str, dict[str, Case]] = {}
    for case in cases:
        by_clip.setdefault(case.clip, {})[case.camera] = case
    index: dict[Key, list[int]] = {}
    xy: dict[Key, list[list[float]]] = {}
    total = off_grid = 0
    for clip, views in by_clip.items():
        row = manifest["references"][f"video_000/{clip}"]
        document = FileRef.from_manifest(directory, row).read_json()
        media = document["identity"]["video_sha256"]
        if any(media[camera] != case.media_sha256 for camera, case in views.items()):
            raise ValueError(f"{clip}: visual audit refers to other videos")
        for point in document["rows"]:
            if point["state"] != "visible":
                continue
            total += 1
            case = views[point["camera_id"]]
            k = int(np.searchsorted(case.frame, point["frame_index"]))
            if k == len(case.frame) or case.frame[k] != point["frame_index"]:
                off_grid += 1
                continue
            index.setdefault(case.key, []).append(k)
            xy.setdefault(case.key, []).append(point["center_px"])
    return AuditPoints(
        {key: np.array(value, np.int64) for key, value in index.items()},
        {key: np.array(value, np.float64) for key, value in xy.items()},
        total, off_grid,
    )

