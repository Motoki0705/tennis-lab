"""One-time import of the old 720p JPEG store and hash-verified originals."""

from __future__ import annotations

import csv
import hashlib
import io
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, TypedDict, cast
from zipfile import ZipFile

import numpy as np

from src.tasks.annotation.migration.legacy_format.contracts import (
    BallAnnotation,
    ClipManifest,
    parse_annotation,
)
from src.tasks.ball_detection.data.datasets.contracts import (
    BallObservation,
    ClipMetadata,
    Coordinate,
    DatasetName,
    Event,
    FrameRecord,
    MeijiClip,
    MeijiClipInfo,
    MeijiFrame,
    PointKind,
    Split,
    TrackNetClip,
    TrackNetFrame,
    WebClip,
    WebFrame,
    clip_paths,
)
from src.tasks.ball_detection.data.datasets.integrity import file_hash, parse_json
from src.tasks.ball_detection.data.datasets.writer import DatasetWriter
from src.tasks.ball_detection.data.store import (
    EVENT_NAMES,
    POINT_KIND_NAMES,
    BallFrameStore,
    ClipRecord,
)
from src.tasks.ball_detection.generate_dataset.frame_store.sources.meiji import (
    EXPECTED_VISIBILITY,
)
from src.tasks.ball_detection.generate_dataset.frame_store.sources.tracknet import (
    COLUMNS,
)
from src.tasks.base.annotation.contracts import relative_path

SOURCE_NAMES: dict[DatasetName, str] = {
    "web": "chat_annotation",
    "tracknet": "tracknet",
    "meiji": "meiji",
}


@dataclass(frozen=True, slots=True)
class LegacyFrame:
    frame_index: int
    pts: int
    annotated: bool
    is_target: bool
    break_before: bool
    event: Event
    points: tuple[tuple[str, PointKind, Coordinate | None, bool], ...]


def legacy_frames(store: BallFrameStore, clip: ClipRecord) -> Iterator[LegacyFrame]:
    frames = store.frames
    for row in store.clip_rows(clip):
        points = store.instances_of(int(row))
        yield LegacyFrame(
            int(frames["frame_index"][row]),
            int(frames["pts"][row]),
            bool(frames["annotated"][row]),
            bool(frames["is_target"][row]),
            bool(frames["segment_break"][row]),
            cast(Event, EVENT_NAMES[int(frames["event"][row])]),
            tuple(
                (
                    clip.track_ids[int(track)],
                    cast(PointKind, POINT_KIND_NAMES[int(kind)]),
                    (float(xy[0]), float(xy[1])) if np.isfinite(xy[0]) else None,
                    bool(occluded),
                )
                for track, kind, xy, occluded in zip(
                    points.track_index,
                    points.point_kind,
                    points.xy,
                    points.occluded,
                    strict=True,
                )
            ),
        )


def require_original(data: bytes, digest: str, label: str) -> bytes:
    actual = hashlib.sha256(data).hexdigest()
    if actual != digest:
        raise ValueError(f"{label}: original SHA-256 {actual} differs from {digest}")
    return data


def clip_base(clip: ClipRecord) -> dict[str, Any]:
    shard, index = clip_paths(clip.clip_id)
    return {
        "clip_id": clip.clip_id,
        "recording_id": clip.group_id,
        "camera_id": clip.camera_id,
        "frame_count": clip.frame_count,
        "image_size": (clip.width, clip.height),
        "native_size": (clip.source_width, clip.source_height),
        "fps": clip.fps,
        "time_base": clip.time_base,
        "shard": shard,
        "image_index": index,
        "annotation_sha256": clip.annotation_sha256,
        "media_sha256": clip.media_sha256,
    }


def _matches_native(
    stored: Coordinate | None,
    native: Coordinate | None,
    scale: float,
    *,
    previously_stored: bool = False,
) -> bool:
    if native is None or stored is None:
        return native is None and stored is None
    # The 720p derivation rescaled the previous store's float32 pixels in
    # float64. Clips carried through unchanged were scaled from native pixels.
    before = np.asarray(
        native, dtype=np.float32 if previously_stored else np.float64
    ).astype(np.float64)
    expected = (before * scale).astype(np.float32)
    return bool(stored[0] == expected[0] and stored[1] == expected[1])


def _resize_receipt(store: BallFrameStore, clip: ClipRecord) -> dict[str, Any] | None:
    path = store.directory / "provenance" / "resized" / f"{clip.index}.json"
    if not path.is_file():
        return None
    receipt = cast(dict[str, Any], parse_json(path.read_bytes()))
    settings = receipt["input"]
    if (settings["clip_index"], settings["source_size"], settings["stored_size"]) != (
        clip.index,
        [clip.source_width, clip.source_height],
        [clip.width, clip.height],
    ):
        raise ValueError(
            f"{clip.clip_id}: 720p derivation receipt has different dimensions or clip index"
        )
    return receipt


def _web_manifest(root: Path, clip: ClipRecord, original_id: str) -> ClipManifest:
    kit, clip_name = original_id.removeprefix(clip.group_id + "__").split("__", 1)
    bundle = root / "_preparation" / clip.group_id / kit
    data = (bundle / "clips" / clip_name / "clip_manifest.json").read_bytes()
    manifest = ClipManifest.model_validate(parse_json(data))
    receipt = parse_json((bundle / "ready" / f"{clip_name}.json").read_bytes())
    if receipt["files"] != {
        "clip_manifest.json": hashlib.sha256(data).hexdigest(),
        manifest.filename: clip.media_sha256,
    }:
        raise ValueError(
            f"{clip.clip_id}: prepared manifest receipt disagrees with old media"
        )
    if (
        Path(manifest.filename).stem != original_id
        or manifest.source.source_id != clip.group_id
        or manifest.sha256 != clip.media_sha256
        or len(manifest.frames) != clip.frame_count
        or (manifest.width, manifest.height) != (clip.source_width, clip.source_height)
        or Fraction(manifest.nominal_fps) != Fraction(clip.fps)
    ):
        raise ValueError(
            f"{clip.clip_id}: prepared manifest metadata disagrees with old clip"
        )
    return manifest


class WebOriginals:
    def __init__(self, local_root: Path, distribution_root: Path) -> None:
        self.local = local_root
        self.distribution = distribution_root
        records = parse_json((distribution_root / "metadata.json").read_bytes())[
            "clips"
        ]
        self.remote = {
            item["clip_id"]: item
            for item in records
            if item["source"] == "chat_annotation"
        }

    def read(
        self,
        store: BallFrameStore,
        clip: ClipRecord,
        original_path: str,
    ) -> tuple[WebClip, tuple[FrameRecord, ...], str]:
        original_id = clip.clip_id.split("/", 1)[1]
        if "/expansion_20261012/" in original_path:
            remote = self.remote[clip.clip_id]
            if remote["annotation_sha256"] != clip.annotation_sha256:
                raise ValueError(
                    f"{clip.clip_id}: Drive metadata refers to a different original annotation"
                )
            name = relative_path(remote["annotation_path"])
            if not name.startswith("annotations/"):
                raise ValueError(f"{clip.clip_id}: invalid Drive annotation reference")
            path = self.distribution / name
            manifest = None
            origin = "web_drive"
        else:
            path = (
                self.local / "annotated" / "processed" / "ball" / f"{original_id}.json"
            )
            manifest = _web_manifest(self.local, clip, original_id)
            origin = "web_local"
        annotation = parse_annotation(
            parse_json(
                require_original(
                    path.read_bytes(), clip.annotation_sha256, clip.clip_id
                )
            )
        )
        if not isinstance(annotation, BallAnnotation) or (
            annotation.clip_id,
            annotation.width,
            annotation.height,
            annotation.frame_count,
            len(annotation.frames),
        ) != (
            original_id,
            clip.source_width,
            clip.source_height,
            clip.frame_count,
            clip.frame_count,
        ):
            raise ValueError(
                f"{clip.clip_id}: original Web annotation axis disagrees with the old clip"
            )
        rows = []
        previously_stored = _resize_receipt(store, clip) is not None
        timing_ratio = (
            None
            if manifest is None
            else Fraction(manifest.time_base) / Fraction(clip.time_base)
        )
        for label, old in zip(
            annotation.frames, legacy_frames(store, clip), strict=True
        ):
            index = old.frame_index
            timing = None if manifest is None else manifest.frames[index]
            if (
                label.frame_index,
                label.reviewed,
                label.interpolation_break,
                len(label.balls),
            ) != (
                index,
                old.annotated,
                old.break_before,
                len(old.points),
            ) or (
                timing is not None
                and timing_ratio is not None
                and (
                    timing.is_target != old.is_target
                    or timing.clip_pts * timing_ratio != old.pts
                )
            ):
                raise ValueError(
                    f"{clip.clip_id} frame {index}: Web reviewed, coverage, boundary, PTS or ball count disagrees"
                )
            balls = []
            for declared, (track, kind, xy, occluded) in zip(
                label.balls, old.points, strict=True
            ):
                native = (
                    None
                    if declared.center_px is None
                    else (float(declared.center_px[0]), float(declared.center_px[1]))
                )
                if track != declared.track_id or not _matches_native(
                    xy, native, clip.scale, previously_stored=previously_stored
                ):
                    raise ValueError(
                        f"{clip.clip_id} frame {index}: Web track or stored coordinates disagree with {native}"
                    )
                balls.append(
                    BallObservation(
                        track_id=track,
                        kind=kind,
                        xy_image=xy,
                        xy_native=native,
                        occluded=occluded,
                        reported_visibility=declared.status,
                        support_frames=declared.interpolation_frames,
                        confidence=None,
                    )
                )
            rows.append(
                WebFrame(
                    frame_index=index,
                    pts=old.pts,
                    source_frame_index=None
                    if timing is None
                    else timing.source_frame_index,
                    source_pts=None if timing is None else timing.source_pts,
                    is_target=old.is_target,
                    reviewed=label.reviewed,
                    notes=label.notes,
                    break_before=label.interpolation_break,
                    balls=tuple(balls),
                )
            )
        provenance = cast(list[dict[str, Any]], store.metadata["clips"])[clip.index][
            "provenance"
        ]
        metadata = WebClip(
            **clip_base(clip),
            dataset="web",
            annotation=f"annotations/{original_id}.jsonl",
            title=provenance["source_title"],
            annotation_status=annotation.status,
            annotation_issues=annotation.issues,
            source_media_sha256=None if manifest is None else manifest.source.sha256,
            source_time_base=None if manifest is None else manifest.time_base,
        )
        return metadata, tuple(rows), origin


def _tracknet_labels(data: bytes) -> tuple[dict[str, int | str | None], ...]:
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


class TrackNetOriginals:
    def __init__(self, local: Path, drive: Path, stack: ExitStack) -> None:
        self.local = local
        self.drive = drive
        zip_path = local / "Dataset.zip"
        self.archive = (
            stack.enter_context(ZipFile(zip_path)) if zip_path.is_file() else None
        )

    def read(
        self, store: BallFrameStore, clip: ClipRecord
    ) -> tuple[TrackNetClip, tuple[FrameRecord, ...], list[str]]:
        _, game, name = clip.clip_id.split("/")
        suffix = f"{game}/{name}/Label.csv"
        copies = {
            origin: path.read_bytes()
            for origin, path in (
                ("tracknet_drive", self.drive / suffix),
                ("tracknet_extracted", self.local / "extracted" / "Dataset" / suffix),
            )
            if path.is_file()
        }
        member = f"Dataset/{suffix}"
        if self.archive is not None and member in self.archive.NameToInfo:
            copies["tracknet_zip"] = self.archive.read(member)
        for origin, data in copies.items():
            require_original(data, clip.annotation_sha256, f"{clip.clip_id} ({origin})")
        raw = _tracknet_labels(next(iter(copies.values()))) if copies else ()
        if copies and len(raw) != clip.frame_count:
            raise ValueError(
                f"{clip.clip_id}: original CSV coverage disagrees with old clip"
            )
        rows = []
        for old in legacy_frames(store, clip):
            original = (
                raw[old.frame_index]
                if copies
                else {
                    "filename": f"{old.frame_index:04d}.jpg",
                    "visibility": None,
                    "raw_x": None,
                    "raw_y": None,
                    "raw_status": None,
                }
            )
            kind = xy = None
            if old.points:
                ((track, kind, xy, occluded),) = old.points
                if (
                    track != "ball"
                    or xy is None
                    or occluded != (kind == "occlusion_estimated")
                ):
                    raise ValueError(
                        f"{clip.clip_id} frame {old.frame_index}: invalid old TrackNet ball"
                    )
            rows.append(
                TrackNetFrame.model_validate(
                    {
                        **original,
                        "frame_index": old.frame_index,
                        "pts": old.pts,
                        "kind": kind,
                        "stored_x": None if xy is None else xy[0],
                        "stored_y": None if xy is None else xy[1],
                        "event": old.event,
                    }
                )
            )
        metadata = TrackNetClip(
            **clip_base(clip),
            dataset="tracknet",
            annotation=f"annotations/{game}/{name}.csv",
            original_annotation_available=bool(copies),
            pts_source="nominal_fps",
        )
        return metadata, tuple(rows), sorted(copies)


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


def _meiji_3cam(
    store: BallFrameStore,
    clip: ClipRecord,
    root: Path,
    writer: DatasetWriter,
    written: set[str],
) -> tuple[MeijiClip, tuple[FrameRecord, ...]]:
    _, recording, clip_name, camera = clip.clip_id.split("/")
    folder = root / recording / "clips" / clip_name
    sidecar = f"recordings/{recording}/clips/{clip_name}/clip.json"
    if sidecar not in written:
        data = (folder / "clip.json").read_bytes()
        info = meiji_clip_info(
            data,
            sync_source=parse_json(data)["sync_source"],
            sync_sha256=None,
            events_sha256=None,
            split_sha256=None,
        )
        writer.sidecar(sidecar, info)
        written.add(sidecar)
    data = require_original(
        (folder / "outsource" / f"{camera}_annotations.json").read_bytes(),
        clip.annotation_sha256,
        clip.clip_id,
    )
    original = parse_json(data)
    source = original["source"]
    if original["schema_version"] != "video_ball_annotation.v2" or (
        source["sha256"],
        source["width"],
        source["height"],
        source["frame_count"],
        source["time_base"],
        Fraction(source["fps_numerator"], source["fps_denominator"]),
        len(original["frames"]),
    ) != (
        clip.media_sha256,
        clip.source_width,
        clip.source_height,
        clip.frame_count,
        clip.time_base,
        Fraction(clip.fps),
        clip.frame_count,
    ):
        raise ValueError(
            f"{clip.clip_id}: original Meiji 3cam clip axis or media disagrees"
        )
    rows = []
    for label, old in zip(original["frames"], legacy_frames(store, clip), strict=True):
        ((track, kind, xy, occluded),) = old.points
        center = label["center_px"]
        native = None if center is None else (float(center["x"]), float(center["y"]))
        if (
            (
                label["frame_index"],
                label["pts"],
                str(label["track_id"]),
                label["status"],
                label["break_before"],
            )
            != (old.frame_index, old.pts, track, kind, old.break_before)
            or label["visibility"] != EXPECTED_VISIBILITY[kind]
            or not _matches_native(xy, native, clip.scale)
        ):
            raise ValueError(
                f"{clip.clip_id} frame {old.frame_index}: original Meiji 3cam point, timing or boundary disagrees"
            )
        normalized = label["center_normalized"]
        rows.append(
            MeijiFrame.model_validate(
                {
                    "frame_index": old.frame_index,
                    "pts": old.pts,
                    "annotation_pts": label["pts"],
                    "time_seconds": label["timestamp_seconds"],
                    "notes": None,
                    "break_before": label["break_before"],
                    "segment_id": label["segment_id"],
                    "coordinate_source": label["coordinate_source"],
                    "normalized_xy": None
                    if normalized is None
                    else (normalized["x"], normalized["y"]),
                    "review_decision": label["review_decision"],
                    "image_score": label["image_score"],
                    "occlusion_estimation": label["occlusion_estimation"],
                    "point": {
                        "track_id": track,
                        "kind": kind,
                        "xy_image": xy,
                        "xy_native": native,
                        "occluded": occluded,
                        "reported_visibility": label["visibility"],
                        "support_frames": label["support_frames"],
                        "confidence": None,
                    },
                }
            )
        )
    review = original["review"]
    metadata = MeijiClip(
        **clip_base(clip),
        dataset="meiji",
        recording_kind="3cam",
        clip_info=sidecar,
        annotation=f"recordings/{recording}/clips/{clip_name}/{camera}.jsonl",
        events=None,
        created_by=review["reviewer"],
        reviewed_at=review.get("reviewed_at"),
        review_sha256=review.get("review_file_sha256"),
        annotation_notes=original.get("annotation_notes"),
        track_scope=original["target"].get("scope"),
    )
    return metadata, tuple(rows)


class LegacyEvidence(TypedDict):
    clip_id: str
    frames: int
    original_annotation_sha256: str
    verified_origins: list[str]
    old_shard_sha256: str


def migrate_legacy(
    old: BallFrameStore,
    writer: DatasetWriter,
    *,
    web: WebOriginals | None,
    tracknet: TrackNetOriginals | None,
    meiji_root: Path | None,
) -> tuple[list[tuple[ClipMetadata, Split]], list[LegacyEvidence]]:
    if old.metadata["schema_version"] != "ball_detection_frames.v1":
        raise ValueError("Migration expects the legacy JPEG store with v1 frame tables")
    records = []
    evidence: list[LegacyEvidence] = []
    written: set[str] = set()
    metadata = cast(list[dict[str, Any]], old.metadata["clips"])
    source = SOURCE_NAMES[writer.dataset]
    for clip in (clip for clip in old.clips if clip.source == source):
        if source == "chat_annotation" and web is not None:
            header, rows, origin = web.read(
                old, clip, metadata[clip.index]["annotation_path"]
            )
            origins = [origin]
        elif source == "tracknet" and tracknet is not None:
            header, rows, origins = tracknet.read(old, clip)
        elif source == "meiji" and meiji_root is not None:
            header, rows = _meiji_3cam(old, clip, meiji_root, writer, written)
            origins = ["meiji_3cam_archive"]
        else:
            raise ValueError(f"Missing original annotation input for {source}")
        indices = old.clip_rows(clip)
        shard_sha256 = writer.link_clip(
            header,
            rows,
            old.image_path(clip),
            old.frames["offset"][indices],
            old.frames["length"][indices],
        )
        resize = _resize_receipt(old, clip)
        if resize is not None and shard_sha256 != resize["shard_sha256"]:
            raise ValueError(
                f"{clip.clip_id}: legacy shard disagrees with its recorded 720p SHA-256"
            )
        if (
            any(origin.startswith("tracknet_") for origin in origins)
            and shard_sha256 != clip.media_sha256
        ):
            raise ValueError(
                f"{clip.clip_id}: old TrackNet shard differs from the original JPEG sequence SHA-256"
            )
        records.append((header, clip.split))
        evidence.append(
            {
                "clip_id": clip.clip_id,
                "frames": clip.frame_count,
                "original_annotation_sha256": clip.annotation_sha256,
                "verified_origins": origins,
                "old_shard_sha256": shard_sha256,
            }
        )
        if len(records) % 50 == 0:
            print(
                f"{writer.dataset}: converted {len(records)} legacy camera-clips",
                flush=True,
            )
    return records, evidence


def legacy_identity(old: BallFrameStore) -> dict[str, str]:
    return {
        name: file_hash(old.directory / name)[2]
        for name in ("metadata.json", "index.npz")
    }
