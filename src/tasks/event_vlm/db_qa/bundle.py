"""Pack and load synchronized, layout-composed DB QA video bundles for GPU training/eval."""

from __future__ import annotations

import hashlib
import io
import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast
from zipfile import ZipFile

import av
import numpy as np
from PIL import Image

from src.tasks.event_vlm.camera_layout import compose_multiview_frame, video_item_count
from src.tasks.event_vlm.media import decoded_frame_index, video_clock
from src.tasks.event_vlm.sources import within
from src.tasks.event_vlm.vlm_inputs import VideoFrames
from src.utils.inference_benchmark_inputs import read_pinned_bytes, read_pinned_json
from src.utils.io import write_json_atomic

from .legacy_bundle import read_v1_jpegs
from .schema import QaRecord, VideoWindowSpec
from .sft_bridge import sha256_file_stream

_BUNDLE_SCHEMA = "event_vlm.db_qa_media_bundle.v2"


def _json_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def record_sha256(record: QaRecord) -> str:
    return _json_sha256(record.model_dump(mode="json"))


def _frame_contract_sha256(record: QaRecord) -> str:
    return _json_sha256(
        {"clip_id": record.clip_id, "window": record.window.model_dump(mode="json")}
    )


def _unique_records(records: Sequence[QaRecord]) -> dict[str, QaRecord]:
    if not records:
        raise ValueError("A DB QA media bundle requires at least one record")
    unique: dict[str, QaRecord] = {}
    for record in records:
        if record.clip_id != record.window.clip_id:
            raise ValueError(
                f"Record and window clip_id differ for {record.variant_id}"
            )
        if unique.setdefault(record.variant_id, record) != record:
            raise ValueError(
                f"Conflicting DB QA records for variant_id {record.variant_id}"
            )
    return unique


def _bundle_entries(manifest: dict[str, Any]) -> dict[str, Any]:
    if (
        manifest.get("schema_version") != _BUNDLE_SCHEMA
        or not isinstance(manifest.get("records_sha256"), str)
        or not isinstance(manifest.get("split"), list)
        or not isinstance(manifest.get("entries"), dict)
    ):
        raise ValueError(
            "DB QA bundle is missing the v2 record contract. Repack with pack-bundle"
        )
    return cast(dict[str, Any], manifest["entries"])


def _checked_entry(
    record: QaRecord, manifest: dict[str, Any], entries: dict[str, Any], digest: str
) -> dict[str, Any]:
    if record.split not in manifest["split"]:
        raise ValueError(f"DB QA bundle split mismatch for {record.variant_id}")
    entry = entries.get(record.variant_id)
    if not isinstance(entry, dict):
        raise ValueError(
            f"variant_id {record.variant_id} not found in DB QA media bundle"
        )
    if entry.get("split") != record.split:
        raise ValueError(f"DB QA bundle split mismatch for {record.variant_id}")
    if entry.get("frame_contract_sha256") != _frame_contract_sha256(record):
        raise ValueError(
            f"DB QA bundle frame contract mismatch for {record.variant_id}"
        )
    if entry.get("record_sha256") != digest:
        raise ValueError(
            f"DB QA bundle record SHA-256 mismatch for {record.variant_id}"
        )
    return entry


def validate_bundle_records(
    records: Sequence[QaRecord], manifest: dict[str, Any]
) -> None:
    """Match the complete record set before encoding. Identical oversamples share one entry."""
    entries = _bundle_entries(manifest)
    unique = _unique_records(records)
    if manifest["split"] != sorted({record.split for record in unique.values()}):
        raise ValueError("DB QA bundle split mismatch for the requested records")
    digests = {}
    for variant_id, record in unique.items():
        digests[variant_id] = digest = record_sha256(record)
        _checked_entry(record, manifest, entries, digest)
    if entries.keys() != unique.keys() or manifest["records_sha256"] != _json_sha256(
        digests
    ):
        raise ValueError(
            "DB QA bundle records_sha256 mismatch for the requested record set"
        )


def load_pinned_val_bundle_entries(
    bundle: Path, expected_sha256: str, records: Sequence[QaRecord]
) -> dict[str, dict[str, Any]]:
    """Validate the v1 readiness bundle against the separately pinned val records."""
    manifest = read_pinned_json(bundle / "manifest.json", expected_sha256)
    entries: dict[str, dict[str, Any]] = manifest["entries"]
    if (
        manifest["schema_version"] != "event_vlm.db_qa_media_bundle.v1"
        or manifest["allowed_splits"] != ["val"]
        or manifest["unique_variants"] != len(records)
        or len(entries) != len(records)
        or entries.keys() != {record.variant_id for record in records}
    ):
        raise ValueError("Fixed DB QA val bundle differs from the pinned record set")
    for record in records:
        entry = entries[record.variant_id]
        window = record.window
        if (
            record.split != "val"
            or entry["split"] != record.split
            or entry["layout"] != window.layout
            or entry["num_videos"]
            != video_item_count(len(window.camera_ids), window.layout)
            or entry["num_frames"] != len(window.sample_frames)
            or entry["composed_size"] != list(window.composed_size)
        ):
            raise ValueError(
                f"Fixed DB QA bundle video metadata differs: {record.variant_id}"
            )
    return entries


def _encode_jpeg_bytes(rgb: np.ndarray[Any, Any], quality: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _decode_jpeg_bytes(raw: bytes) -> np.ndarray[Any, Any]:
    with Image.open(io.BytesIO(raw)) as img:
        arr: np.ndarray[Any, Any] = np.asarray(img.convert("RGB"), dtype=np.uint8)
        return arr


def _physical_frame(window: VideoWindowSpec, cam: str, frame: int) -> int:
    origin = window.camera_origins[cam]
    span_lo, span_hi = window.camera_physical_frame_spans[cam]
    physical: int = origin.source_frame_start + frame
    if (
        not window.start_frame <= frame < window.stop_frame
        or not span_lo <= physical < span_hi
        or (not window.extends_beyond_clip_end and physical > origin.source_frame_end)
    ):
        raise ValueError(
            f"Physical frame {physical} for {window.clip_id}/{cam} outside the requested clip window"
        )
    return physical


def _decode_camera_frames_batch(
    video_path: Path, source_fps: float, sorted_frames: list[int]
) -> dict[int, Image.Image]:
    """Select exact frame indices on each camera's presentation grid."""
    decoded: dict[int, Image.Image] = {}
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        rate = stream.average_rate
        if rate is None or not isclose(float(rate), source_fps, rel_tol=1e-5):
            raise ValueError(
                f"Video stream FPS disagrees with the record: {video_path}"
            )
        size = (stream.width, stream.height)
        clock = video_clock(
            stream, (rate.numerator, rate.denominator), size, stream.frames
        )
        container.seek(
            clock.pts(sorted_frames[0]), stream=stream, backward=True, any_frame=False
        )
        wanted = iter(sorted_frames)
        target = next(wanted)
        previous: int | None = None
        for frame in container.decode(stream):
            physical = decoded_frame_index(cast(av.VideoFrame, frame), clock, size)
            if physical < 0 and previous is None:
                continue  # Pre-roll discarded by the stream's presentation start.
            if (stream.frames and physical >= stream.frames) or (
                previous is not None and physical != previous + 1
            ):
                raise ValueError(
                    f"Decoded frame/PTS discontinuity at {physical}: {video_path}"
                )
            if physical > target:
                raise ValueError(
                    f"Decoded frame {physical} skipped requested frame {target}: {video_path}"
                )
            if physical == target:
                decoded[physical] = frame.to_image()
                next_target = next(wanted, None)
                if next_target is None:
                    return decoded
                target = next_target
            previous = physical
    raise RuntimeError(
        f"Premature EOF decoding {video_path}: first missing frame {target}"
    )


def _clip_frames(
    records: Sequence[QaRecord], raw_video_dir: Path
) -> dict[str, dict[int, Image.Image]]:
    needed_by_cam: dict[str, set[int]] = defaultdict(set)
    fps_by_cam: dict[str, float] = {}
    for record in records:
        win = record.window
        for cam in win.camera_ids:
            fps = win.camera_origins[cam].source_fps
            if fps_by_cam.setdefault(cam, fps) != fps:
                raise ValueError(f"Conflicting source FPS for {record.clip_id}/{cam}")
            needed_by_cam[cam].update(
                _physical_frame(win, cam, f) for f in win.sample_frames
            )
    return {
        cam: _decode_camera_frames_batch(
            raw_video_dir / f"{cam}.mp4", fps_by_cam[cam], sorted(needed)
        )
        for cam, needed in needed_by_cam.items()
    }


def _frame_indices(window: VideoWindowSpec) -> tuple[int, ...]:
    return tuple(f - window.sample_frames[0] for f in window.sample_frames)


def _pack_window(
    record: QaRecord,
    decoded: dict[str, dict[int, Image.Image]],
    stage: Path,
    jpeg_quality: int,
) -> dict[str, Any]:
    win = record.window
    num_videos = video_item_count(len(win.camera_ids), win.layout)
    per_video_jpegs: list[list[bytes]] = [[] for _ in range(num_videos)]
    for frame in win.sample_frames:
        cam_arrays = [
            np.asarray(
                decoded[cam][_physical_frame(win, cam, frame)].resize(
                    win.cell_size, Image.Resampling.BILINEAR
                ),
                dtype=np.uint8,
            )
            for cam in win.camera_ids
        ]
        for jpegs, rgb in zip(
            per_video_jpegs,
            compose_multiview_frame(cam_arrays, win.layout),
            strict=True,
        ):
            jpegs.append(_encode_jpeg_bytes(rgb, jpeg_quality))

    return _write_packed_window(record, per_video_jpegs, stage)


def _write_packed_window(
    record: QaRecord, per_video_jpegs: Sequence[Sequence[bytes]], stage: Path
) -> dict[str, Any]:
    win = record.window
    num_videos = len(per_video_jpegs)
    filename = hashlib.sha256(record.variant_id.encode()).hexdigest()[:24]
    path = stage / "media" / f"{filename}.npz"
    arrays = {
        "fps": np.array(win.fps, dtype=np.float64),
        "frame_indices": np.array(_frame_indices(win), dtype=np.int64),
        "num_videos": np.array(num_videos, dtype=np.int64),
    }
    for i, jpegs in enumerate(per_video_jpegs):
        arrays[f"video_{i}"] = np.frombuffer(b"".join(jpegs), dtype=np.uint8)
        arrays[f"video_{i}_offsets"] = np.cumsum(
            [0, *(len(jpeg) for jpeg in jpegs)], dtype=np.int64
        )
    np.savez(path, **arrays)
    return {
        "path": path.relative_to(stage).as_posix(),
        "sha256": sha256_file_stream(path),
        "bytes": path.stat().st_size,
        "num_videos": num_videos,
        "num_frames": len(win.sample_frames),
        "composed_size": list(win.composed_size),
        "layout": win.layout,
        "split": record.split,
        "record_sha256": record_sha256(record),
        "frame_contract_sha256": _frame_contract_sha256(record),
    }


def _write_bundle_manifest(
    stage: Path,
    entries: dict[str, dict[str, Any]],
    *,
    allowed_splits: set[str],
    jpeg_quality: int,
) -> dict[str, Any]:
    manifest = {
        "schema_version": _BUNDLE_SCHEMA,
        "allowed_splits": sorted(allowed_splits),
        "split": sorted({entry["split"] for entry in entries.values()}),
        "records_sha256": _json_sha256(
            {variant: entry["record_sha256"] for variant, entry in entries.items()}
        ),
        "unique_variants": len(entries),
        "total_bytes": sum(entry["bytes"] for entry in entries.values()),
        "jpeg_quality": jpeg_quality,
        "entries": entries,
    }
    path = stage / "manifest.json"
    write_json_atomic(path, manifest)
    manifest["manifest_sha256"] = sha256_file_stream(path)
    return manifest


def pack_db_qa_media_bundle(
    records: Sequence[QaRecord],
    raw_video_dir: Path,
    output_dir: Path,
    *,
    allowed_splits: Sequence[str] = ("train",),
    jpeg_quality: int = 92,
    verify_media_sha256: bool = True,
) -> dict[str, Any]:
    """Pack unique QA variants and pin their records and layout-composed frames."""
    allowed_set = set(allowed_splits)
    if "test" in allowed_set:
        raise ValueError("test split is strictly forbidden in media bundles")
    splits = {record.split for record in records}
    if not splits <= allowed_set:
        raise ValueError(
            f"Record splits {sorted(splits)} must be within {sorted(allowed_set)}"
        )
    if output_dir.exists():
        raise FileExistsError(output_dir)
    unique = _unique_records(records)

    verified_cam_hashes: dict[str, str] = {}
    by_clip: dict[str, list[QaRecord]] = defaultdict(list)
    for variant_id in sorted(unique):
        record = unique[variant_id]
        by_clip[record.clip_id].append(record)
        if verify_media_sha256:
            for cam, expected in record.media_sha256.items():
                if cam not in verified_cam_hashes:
                    verified_cam_hashes[cam] = sha256_file_stream(
                        raw_video_dir / f"{cam}.mp4"
                    )
                if verified_cam_hashes[cam] != expected:
                    raise ValueError(f"Media SHA-256 mismatch for {cam}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        stage = Path(temporary) / "bundle"
        (stage / "media").mkdir(parents=True)
        entries = {}
        for clip_id in sorted(by_clip):
            clip_records = by_clip[clip_id]
            frames = _clip_frames(clip_records, raw_video_dir)
            for record in clip_records:
                entries[record.variant_id] = _pack_window(
                    record, frames, stage, jpeg_quality
                )
        manifest = _write_bundle_manifest(
            stage, entries, allowed_splits=allowed_set, jpeg_quality=jpeg_quality
        )
        stage.rename(output_dir)
    return manifest


def repack_pinned_v1_train_bundle(
    records: Sequence[QaRecord],
    bundle_dir: Path,
    bundle_sha256: str,
    output_dir: Path,
) -> dict[str, Any]:
    """Bind the pinned train records to a v2 bundle with identical JPEG bytes."""
    unique = _unique_records(records)
    if any(record.split != "train" for record in unique.values()):
        raise ValueError("A v1 train bundle requires train records")
    manifest = read_pinned_json(bundle_dir / "manifest.json", bundle_sha256)
    source_entries = manifest["entries"]
    if (
        manifest["schema_version"] != "event_vlm.db_qa_media_bundle.v1"
        or manifest["allowed_splits"] != ["train"]
        or manifest["unique_variants"] != len(unique)
        or source_entries.keys() != unique.keys()
    ):
        raise ValueError("Pinned v1 train bundle differs from the train record set")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        stage = Path(temporary) / "bundle"
        (stage / "media").mkdir(parents=True)
        entries = {}
        for variant_id, record in sorted(unique.items()):
            entry = source_entries[variant_id]
            win = record.window
            num_videos = video_item_count(len(win.camera_ids), win.layout)
            if (
                entry["split"] != "train"
                or entry["layout"] != win.layout
                or entry["num_videos"] != num_videos
                or entry["num_frames"] != len(win.sample_frames)
                or entry["composed_size"] != list(win.composed_size)
            ):
                raise ValueError(f"V1 train bundle metadata differs for {variant_id}")
            raw = _read_bundle_payload(record, bundle_dir, entry)
            with np.load(io.BytesIO(raw), allow_pickle=False) as data:
                _check_bundle_arrays(data, record, num_videos)
            jpegs = _read_bundle_v1_jpegs(raw, win, num_videos)
            entries[variant_id] = _write_packed_window(record, jpegs, stage)
        result = _write_bundle_manifest(
            stage,
            entries,
            allowed_splits={"train"},
            jpeg_quality=manifest["jpeg_quality"],
        )
        stage.rename(output_dir)
    return result


def _decode_frames(jpegs: Iterable[bytes], window: VideoWindowSpec) -> VideoFrames:
    indices = _frame_indices(window)
    frames = np.stack([_decode_jpeg_bytes(jpeg) for jpeg in jpegs])
    if frames.shape != (
        len(indices),
        window.composed_size[1],
        window.composed_size[0],
        3,
    ):
        raise ValueError("Decoded bundle dimensions disagree with the record")
    return VideoFrames(frames, fps=window.fps, frame_indices=indices)


def _load_video(
    jpegs: np.ndarray[Any, Any],
    offsets: np.ndarray[Any, Any],
    window: VideoWindowSpec,
) -> VideoFrames:
    if (
        jpegs.dtype != np.uint8
        or jpegs.ndim != 1
        or offsets.dtype != np.int64
        or offsets.shape != (len(window.sample_frames) + 1,)
        or offsets[0] != 0
        or offsets[-1] != len(jpegs)
        or np.any(offsets[1:] <= offsets[:-1])
    ):
        raise ValueError("Invalid bundle JPEG bytes or offsets")
    return _decode_frames(
        (
            jpegs[start:stop].tobytes()
            for start, stop in zip(offsets[:-1], offsets[1:], strict=True)
        ),
        window,
    )


def _read_bundle_v1_jpegs(
    raw: bytes, window: VideoWindowSpec, num_videos: int
) -> list[tuple[bytes, ...]]:
    jpegs = []
    videos = [f"video_{index}.npy" for index in range(num_videos)]
    with ZipFile(io.BytesIO(raw)) as archive:
        names = ["fps.npy", "frame_indices.npy", "num_videos.npy", *videos]
        if sorted(archive.namelist()) != sorted(names):
            raise ValueError("DB QA v1 bundle members differ from the frame contract")
        for name in videos:
            with archive.open(name) as stream:
                jpegs.append(read_v1_jpegs(stream, len(window.sample_frames)))
    return jpegs


def load_bundled_video_payloads(
    record: QaRecord,
    bundle_dir: Path,
    manifest: dict[str, Any],
) -> tuple[VideoFrames, ...]:
    """Verify this record and payload, then decode the bundle without pickle."""
    entries = _bundle_entries(manifest)
    entry = _checked_entry(record, manifest, entries, record_sha256(record))
    return decode_bundle_entry(record, bundle_dir, entry)


def decode_bundle_entry(
    record: QaRecord,
    bundle_dir: Path,
    entry: dict[str, Any],
    *,
    legacy_v1: bool = False,
) -> tuple[VideoFrames, ...]:
    """Decode a manifest-verified entry, checking the payload and video metadata."""
    if legacy_v1 and record.split != "val":
        raise ValueError("The v1 decoder requires a pinned val record")
    win = record.window
    expected_videos = video_item_count(len(win.camera_ids), win.layout)
    raw = _read_bundle_payload(record, bundle_dir, entry)
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        _check_bundle_arrays(data, record, expected_videos)
        if not legacy_v1:
            return tuple(
                _load_video(data[f"video_{i}"], data[f"video_{i}_offsets"], win)
                for i in range(expected_videos)
            )
    return tuple(
        _decode_frames(jpegs, win)
        for jpegs in _read_bundle_v1_jpegs(raw, win, expected_videos)
    )


def _read_bundle_payload(
    record: QaRecord, bundle_dir: Path, entry: dict[str, Any]
) -> bytes:
    raw: bytes = read_pinned_bytes(within(bundle_dir, entry["path"]), entry["sha256"])
    if len(raw) != entry["bytes"]:
        raise ValueError(f"DB QA bundle file size mismatch for {record.variant_id}")
    return raw


def _check_bundle_arrays(data: Any, record: QaRecord, expected_videos: int) -> None:
    win = record.window
    if (
        data["num_videos"].item() != expected_videos
        or data["fps"].item() != win.fps
        or not np.array_equal(data["frame_indices"], _frame_indices(win))
    ):
        raise ValueError(
            f"DB QA bundle video metadata differs from the record: {record.variant_id}"
        )
