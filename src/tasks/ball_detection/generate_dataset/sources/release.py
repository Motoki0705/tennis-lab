"""Generate a TrackNet dataset from the distribution CSV and original JPEGs."""

from __future__ import annotations

import csv
import hashlib
import io
from collections.abc import Mapping
from pathlib import Path

import cv2

from src.tasks.ball_detection.data.datasets.contracts import (
    TRACKNET_EVENTS,
    Split,
    TrackNetClip,
    TrackNetFrame,
    clip_paths,
)
from src.tasks.ball_detection.data.datasets.writer import DatasetWriter

COLUMNS = ("file name", "visibility", "x-coordinate", "y-coordinate", "status")


def tracknet_labels(data: bytes) -> tuple[dict[str, int | str | None], ...]:
    reader = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""), strict=True)
    if tuple(reader.fieldnames or ()) != COLUMNS:
        raise ValueError("Unexpected original TrackNet CSV columns")
    rows = []
    for line in reader:
        if set(line) != set(COLUMNS) or any(value is None for value in line.values()):
            raise ValueError("Malformed original TrackNet CSV row")
        rows.append(
            {
                "filename": line[COLUMNS[0]],
                **{
                    k: int(line[label]) if line[label] else None
                    for k, label in zip(
                        ("visibility", "raw_x", "raw_y", "raw_status"),
                        COLUMNS[1:],
                        strict=True,
                    )
                },
            }
        )
    return tuple(rows)


def write_release(
    writer: DatasetWriter, root: Path, fps: int, groups: Mapping[str, Split]
) -> list[tuple[TrackNetClip, Split]]:
    if {path.name for path in root.iterdir()} != groups.keys():
        raise ValueError("TrackNet split must cover exactly the game directories")
    records = []
    for game, split in groups.items():
        clips = sorted((root / game).iterdir(), key=lambda p: (len(p.name), p.name))
        if (
            not clips
            or not game.startswith("game")
            or any(
                not path.is_dir() or not path.name.startswith("Clip") for path in clips
            )
        ):
            raise ValueError("Expected game/Clip directories")
        for path in clips:
            labels = (path / "Label.csv").read_bytes()
            raw = tracknet_labels(labels)
            names = [f"{i:04d}.jpg" for i in range(len(raw))]
            if (
                not names
                or [row["filename"] for row in raw] != names
                or sorted(p.name for p in path.glob("*.jpg")) != names
            ):
                raise ValueError(
                    f"{path}: labels and JPEG files must be numbered in order"
                )
            first = cv2.imread(str(path / names[0]), cv2.IMREAD_COLOR)
            if first is None:
                raise ValueError(f"{path}: unreadable JPEG")
            height, width = first.shape[:2]
            rows = []
            for i, row in enumerate(raw):
                visibility = row["visibility"]
                x, y, status = row["raw_x"], row["raw_y"], row["raw_status"]
                if visibility not in (0, 1, 2, 3) or status not in (None, 0, 1, 2):
                    raise ValueError(f"{path} frame {i}: invalid visibility or status")
                kind = (
                    None
                    if visibility == 0
                    else ("occlusion_estimated" if visibility == 3 else "observed")
                )
                rows.append(
                    TrackNetFrame.model_validate(
                        dict(
                            **row,
                            frame_index=i,
                            pts=i,
                            kind=kind,
                            stored_x=min(width - 1, x)
                            if kind and isinstance(x, int)
                            else None,
                            stored_y=min(height - 1, y)
                            if kind and isinstance(y, int)
                            else None,
                            event=TRACKNET_EVENTS[int(status)]
                            if status is not None
                            else "unlabeled",
                        )
                    )
                )
            clip_id = f"tracknet/{game}/{path.name}"
            shard, index = clip_paths(clip_id)
            images = [path / name for name in names]
            sha = hashlib.sha256()
            for image in images:
                sha.update(image.read_bytes())
            clip = TrackNetClip(
                dataset="tracknet",
                clip_id=clip_id,
                recording_id=game,
                frame_count=len(rows),
                native_size=(width, height),
                image_size=(width, height),
                fps=str(fps),
                time_base=f"1/{fps}",
                shard=shard,
                image_index=index,
                annotation=f"annotations/{game}/{path.name}.csv",
                annotation_sha256=hashlib.sha256(labels).hexdigest(),
                media_sha256=sha.hexdigest(),
                original_annotation_available=True,
                pts_source="nominal_fps",
            )
            writer.jpeg_clip(
                clip, tuple(rows), (image.read_bytes() for image in images)
            )
            records.append((clip, split))
    return records
