"""Meiji 4cam import from the match manifest, media and scene splits."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
from numpy.typing import NDArray

from src.tasks.ball_detection.data.datasets.contracts import (
    ClipMetadata,
    Coordinate,
    FrameRecord,
    MeijiClip,
    MeijiClipInfo,
    MeijiFrame,
    Split,
    clip_paths,
    inside,
    resize_by_endpoints,
)
from src.tasks.ball_detection.data.datasets.events import ClipEvents
from src.tasks.ball_detection.data.datasets.integrity import file_hash, parse_json
from src.tasks.ball_detection.data.datasets.reader import Splits
from src.tasks.ball_detection.data.datasets.writer import DatasetWriter
from src.tasks.ball_detection.video_identity import Occlusion, occlusion_flag
from src.tasks.base.annotation.contracts import content_digest, relative_path
from src.tennis_scene.ball_positions import MatchBallPositions
from src.utils.data.verification import file_version

FPS = Fraction(60000, 1001)
NATIVE = (1920, 1080)
STORED = (1280, 720)
CAMERAS = ("cam0", "cam1", "cam2", "cam3")


@dataclass(frozen=True, slots=True)
class MatchClip:
    info: MeijiClipInfo
    split: Split
    events: ClipEvents
    positions: dict[str, Any]
    positions_sha256: str
    media: dict[str, Path]

    @property
    def output_dir(self) -> str:
        recording, name = self.info.clip_id.split("/")
        return f"recordings/{recording}/clips/{name}"


def require_original(data: bytes, digest: str, label: str) -> bytes:
    actual = hashlib.sha256(data).hexdigest()
    if actual != digest:
        raise ValueError(f"{label}: original SHA-256 {actual} differs from {digest}")
    return data


def meiji_clip_info(
    data: bytes,
    *,
    sync_source: str,
    sync_sha256: str | None,
    events_sha256: str | None,
    split_sha256: str | None,
) -> MeijiClipInfo:
    original = parse_json(data)
    cameras = []
    if original["camera_ids"] != [
        camera["camera_id"] for camera in original["cameras"]
    ]:
        raise ValueError(f"{original['clip_id']}: original camera lists disagree")
    for camera in original["cameras"]:
        entry = {key: value for key, value in camera.items() if key != "video"}
        source = Path(entry["source_path"])
        if source.is_absolute():
            entry["source_path"] = source.as_posix().rsplit("/data/", 1)[-1]
        relative_path(entry["source_path"])
        cameras.append(entry)
    result: MeijiClipInfo = MeijiClipInfo.model_validate(
        {
            "clip_id": original["clip_id"],
            "frame_count": original["num_frames"],
            "native_size": (original["width"], original["height"]),
            "fps": original["fps"],
            "global_start_sec": original["global_start_sec"],
            "global_end_sec": original["global_end_sec"],
            "sync_source": sync_source,
            "sync_sha256": sync_sha256,
            "clip_sha256": hashlib.sha256(data).hexdigest(),
            "events_sha256": events_sha256,
            "split_sha256": split_sha256,
            "exported_at": original["exported_at"],
            "cameras": cameras,
        }
    )

    return result


class MatchInputs:
    """Resolve one fixed match through its current media and annotation inventory."""

    def __init__(self, root: Path) -> None:
        self.root = root
        sums = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        self.hashes: dict[str, str] = {}
        for line in sums:
            digest, path = line.split("  ", 1)
            name = relative_path(path)
            if name in self.hashes:
                raise ValueError(f"Duplicate match checksum path {name}")
            self.hashes[name] = digest
        self.manifest = parse_json(self.read("manifest.json"))
        self.recording = self.manifest["match_id"]
        if self.recording != root.name:
            raise ValueError("Match ID disagrees with input directory")
        split_doc = parse_json(self.read("evaluation/splits.json"))
        if split_doc["match_id"] != self.recording:
            raise ValueError("Scene split identifies another match")
        self.splits = Splits.model_validate(split_doc["splits"]).by_clip()
        self.sync = parse_json(self.read("human_annotation/sync.json"))
        if self.sync["created_by"] != "human" or set(self.sync["offsets_sec"]) != set(
            CAMERAS
        ):
            raise ValueError("Expected human synchronization for all four cameras")
        names = [item["clip_id"] for item in self.manifest["clips"]]
        if len(set(names)) != len(names) or set(names) != {
            f"{self.recording}/{name}" for name in self.splits
        }:
            raise ValueError("Match manifest and scene splits cover different clips")

    def read(self, path: str) -> bytes:
        return require_original(
            (self.root / relative_path(path)).read_bytes(), self.hashes[path], path
        )

    def positions(self, path: str) -> dict[str, Any]:
        return dict(
            MatchBallPositions.model_validate_json(self.read(path)).model_dump(
                mode="json"
            )
        )

    def clips(self) -> Iterator[MatchClip]:
        for item in self.manifest["clips"]:
            yield self.clip(item)

    def clip(self, item: dict[str, Any]) -> MatchClip:
        recording, name = item["clip_id"].split("/")
        prefix = f"clips/{name}/"
        clip_ref = item["clip"]
        clip_path = f"{prefix}clip.json"
        if (
            clip_ref["path"] != clip_path
            or clip_ref["sha256"] != self.hashes[clip_path]
        ):
            raise ValueError(f"{item['clip_id']}: inconsistent manifest clip SHA-256")
        points_path = f"ai_annotation/ball_positions/{name}.json"
        events_path = f"ai_annotation/ball_events/{name}.json"
        clip_bytes = self.read(clip_path)
        native = parse_json(clip_bytes)
        positions = self.positions(points_path)
        event_doc = parse_json(self.read(events_path))
        if event_doc.pop("schema_version") != 1:
            raise ValueError(f"{events_path}: unsupported original event schema")
        events = ClipEvents.model_validate(event_doc)
        info = meiji_clip_info(
            clip_bytes,
            sync_source=self.sync["created_by"],
            sync_sha256=self.hashes["human_annotation/sync.json"],
            events_sha256=self.hashes[events_path],
            split_sha256=self.hashes["evaluation/splits.json"],
        )
        media = {
            camera: self.root / f"{prefix}media/{camera}.mp4" for camera in CAMERAS
        }
        expected_paths = [
            path.relative_to(self.root).as_posix() for path in media.values()
        ]
        if (
            recording != self.recording
            or info.clip_id != item["clip_id"]
            or native["video_paths"] != expected_paths
            or [camera["video"] for camera in native["cameras"]] != expected_paths
            or {camera.camera_id: camera.offset_sec for camera in info.cameras}
            != self.sync["offsets_sec"]
            or events.media_sha256
            != {
                camera: self.hashes[path]
                for camera, path in zip(CAMERAS, expected_paths, strict=True)
            }
        ):
            raise ValueError(
                f"{item['clip_id']}: inconsistent shared camera, sync or media metadata"
            )
        if (
            (
                positions["clip_id"],
                positions["fps"],
                positions["num_frames"],
                positions["width"],
                positions["height"],
            )
            != (info.clip_id, float(FPS), info.frame_count, *NATIVE)
            or positions["coordinate_system"] != "native_pixels_top_left"
            or (events.clip_id, events.fps, events.num_frames)
            != (info.clip_id, info.fps, info.frame_count)
            or (info.native_size, info.fps) != (NATIVE, float(FPS))
            or set(positions["cameras"]) != set(CAMERAS)
        ):
            raise ValueError(
                f"{item['clip_id']}: event or point annotation axis differs from the clip"
            )
        declared = (positions.get("metadata") or {}).get("media_sha256")
        if declared is not None and declared != events.media_sha256:
            raise ValueError(
                f"{info.clip_id}: ball position media SHA-256 differs from the recording"
            )
        return MatchClip(
            info, self.splits[name], events, positions, self.hashes[points_path], media
        )


def camera_labels(clip: MatchClip, camera: str) -> list[dict[str, Any]]:
    annotation = clip.positions["cameras"][camera]
    labels: list[dict[str, Any]] = annotation["frames"]
    if (
        len(labels) != clip.info.frame_count
        or annotation["source"] is not None
        or annotation["target"] is not None
    ):
        raise ValueError(
            f"{clip.info.clip_id}/{camera}: unexpected point coverage or track identity"
        )
    metadata = annotation["metadata"]
    if metadata is not None and (
        metadata["width"],
        metadata["height"],
        metadata["fps"],
        metadata["frame_count"],
    ) != (
        *NATIVE,
        float(FPS),
        len(labels),
    ):
        raise ValueError(
            f"{clip.info.clip_id}/{camera}: inconsistent original point metadata"
        )
    return labels


def _point_row(label: dict[str, Any], index: int, pts: int) -> MeijiFrame:
    if label["xy"] is None:
        raise ValueError(f"Meiji 4cam requires a coordinate at frame {index}")
    xy: Coordinate = tuple(label["xy"])
    occlusion: Occlusion | bool | None = label["occlusion"]
    reported = {}
    if isinstance(occlusion, str):
        reported["reported_occlusion"] = occlusion
        occlusion = occlusion_flag(occlusion)
    if label["frame"] != index:
        raise ValueError(f"Original point annotation omits or duplicates frame {index}")
    result: MeijiFrame = MeijiFrame.model_validate(
        {
            "frame_index": index,
            "pts": pts,
            "annotation_pts": label["pts"],
            "time_seconds": label["time_seconds"],
            **reported,
            "notes": label["notes"],
            "break_before": label["break_before"],
            "segment_id": None,
            "coordinate_source": None,
            "normalized_xy": None,
            "review_decision": None,
            "image_score": None,
            "occlusion_estimation": None,
            "point": {
                "track_id": None,
                "kind": label["state"],
                "xy_image": resize_by_endpoints(xy, NATIVE, STORED),
                "xy_native": xy,
                "occluded": occlusion,
                "reported_visibility": label["reported_visibility"],
                "support_frames": label["support_frames"],
                "confidence": label["confidence"],
            },
        }
    )

    return result


def _encode_camera(
    writer: DatasetWriter,
    clip: MatchClip,
    camera: str,
) -> tuple[MeijiClip, dict[str, object]]:
    path = clip.media[camera]
    before = file_version(path)
    _, length, sha256 = file_hash(path)
    if sha256 != clip.events.media_sha256[camera]:
        raise ValueError(f"{path}: MP4 SHA-256 differs from the scene/event manifest")
    labels = camera_labels(clip, camera)
    clip_id = f"meiji/{clip.info.clip_id}/{camera}"
    recording = clip.info.clip_id.split("/")[0]
    shard, index_path = clip_paths(clip_id)
    points: list[int] = []
    kinds: Counter[str] = Counter()
    outside: Counter[str] = Counter()
    reported_out = 0
    with av.open(str(path)) as container:
        if len(container.streams.video) != 1:
            raise ValueError(f"{path}: expected one video stream")
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        time_base = stream.time_base
        if (
            time_base is None
            or stream.average_rate != FPS
            or (stream.width, stream.height, stream.frames)
            != (
                *NATIVE,
                len(labels),
            )
        ):
            raise ValueError(
                f"{path}: unexpected stream dimensions, frame count or rate"
            )
        header = MeijiClip(
            dataset="meiji",
            clip_id=clip_id,
            recording_id=recording,
            camera_id=camera,
            frame_count=len(labels),
            image_size=STORED,
            native_size=NATIVE,
            fps=str(FPS),
            time_base=str(time_base),
            shard=shard,
            image_index=index_path,
            annotation=f"{clip.output_dir}/{camera}.jsonl",
            annotation_sha256=clip.positions_sha256,
            media_sha256=sha256,
            recording_kind="4cam",
            clip_info=f"{clip.output_dir}/clip.json",
            events=f"{clip.output_dir}/events.json",
            created_by=clip.positions["created_by"],
            reviewed_at=None,
            review_sha256=None,
            annotation_notes=None,
            track_scope=None,
        )

        def frames() -> Iterator[tuple[FrameRecord, NDArray[np.uint8]]]:
            nonlocal reported_out
            for index, (frame, label) in enumerate(
                zip(container.decode(stream), labels, strict=True)
            ):
                if (
                    (frame.width, frame.height) != NATIVE
                    or frame.time_base != time_base
                    or frame.pts is None
                ):
                    raise ValueError(
                        f"{path} frame {index}: invalid decoded dimensions or PTS"
                    )
                pts = frame.pts
                points.append(pts)
                if label["pts"] is not None and label["pts"] != pts:
                    raise ValueError(
                        f"{path} frame {index}: annotation PTS differs from the video"
                    )
                row = _point_row(label, index, pts)
                kinds[row.point.kind] += 1
                if row.point.xy_native is not None and not inside(
                    row.point.xy_native, NATIVE, pixel_centers=True
                ):
                    outside[row.point.kind] += 1
                reported_out += row.point.reported_visibility == "out_of_frame"
                image = frame.to_ndarray(format="bgr24")
                yield (
                    row,
                    np.asarray(
                        cv2.resize(image, STORED, interpolation=cv2.INTER_AREA),
                        dtype=np.uint8,
                    ),
                )

        writer.encode_clip(header, frames())
    if file_version(path) != before:
        raise ValueError(f"{path}: MP4 changed during ingest")
    return header, {
        "clip_id": clip_id,
        "mp4_sha256": sha256,
        "mp4_bytes": length,
        "stream_frames": len(labels),
        "decoded_frames": len(points),
        "pts_sha256": content_digest(points),
        "relative_time_sha256": content_digest(
            [str((pts - points[0]) * time_base) for pts in points]
        ),
        "time_base": str(time_base),
        "kinds": dict(kinds),
        "outside_native_pixel_centers": dict(outside),
        "reported_out_of_frame": reported_out,
    }


def write_match(
    inputs: MatchInputs,
    writer: DatasetWriter,
    *,
    workers: int,
) -> tuple[list[tuple[ClipMetadata, Split]], list[dict[str, object]]]:
    cv2.setNumThreads(1)
    records: list[tuple[ClipMetadata, Split]] = []
    evidence: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, clip in enumerate(inputs.clips(), 1):
            writer.sidecar(f"{clip.output_dir}/clip.json", clip.info)
            writer.sidecar(f"{clip.output_dir}/events.json", clip.events)
            jobs = [
                pool.submit(_encode_camera, writer, clip, camera) for camera in CAMERAS
            ]
            result = [job.result() for job in jobs]
            sync = {item["relative_time_sha256"] for _, item in result}
            if len(sync) != 1:
                raise ValueError(
                    f"{clip.info.clip_id}: camera presentation axes differ"
                )
            records.extend((header, clip.split) for header, _ in result)
            evidence.extend(item for _, item in result)
            print(
                f"Meiji 4cam: encoded {index}/{len(inputs.splits)} synchronized clips",
                flush=True,
            )
    return records, evidence
