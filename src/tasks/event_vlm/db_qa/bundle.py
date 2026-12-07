"""Pack and load synchronized, layout-composed DB QA video bundles for GPU training/eval."""

from __future__ import annotations

import hashlib
import io
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.tasks.event_vlm.camera_layout import compose_multiview_frame, video_item_count
from src.tasks.event_vlm.vlm_inputs import VideoFrames

from .schema import DbQaRecord
from .sft_bridge import sha256_file_stream


def _encode_jpeg_bytes(rgb: np.ndarray[Any, Any], quality: int = 92) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _decode_jpeg_bytes(raw: bytes) -> np.ndarray[Any, Any]:
    with Image.open(io.BytesIO(raw)) as img:
        arr: np.ndarray[Any, Any] = np.asarray(img.convert("RGB"), dtype=np.uint8)
        return arr


def _safe_filename(variant_id: str) -> str:
    return hashlib.sha256(variant_id.encode("utf-8")).hexdigest()[:24] + ".npz"


def _decode_camera_frames_batch(
    video_path: Path,
    *,
    source_fps: float,
    needed_phys_frames: Sequence[int],
) -> dict[int, Image.Image]:
    """Decode all needed physical frames for one camera in a single forward pass."""
    import av

    sorted_frames = sorted(set(needed_phys_frames))
    if not sorted_frames:
        return {}
    targets = [(pf, pf / source_fps) for pf in sorted_frames]
    half_frame_tol = 0.5 / source_fps

    decoded: dict[int, Image.Image] = {}
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        time_base = stream.time_base
        if time_base is None:
            raise ValueError(f"Video stream missing time_base: {video_path}")
        seek_sec = max(0.0, targets[0][1] - 1.0)
        container.seek(int(seek_sec / float(time_base)), stream=stream)
        idx = 0
        for frame in container.decode(video=0):
            if frame.pts is None:
                continue
            sec = float(frame.pts * time_base)
            if sec + half_frame_tol < targets[idx][1]:
                continue
            img = frame.to_image()
            while idx < len(targets) and sec + half_frame_tol >= targets[idx][1]:
                decoded[targets[idx][0]] = img
                idx += 1
            if idx >= len(targets):
                break

    if len(decoded) != len(sorted_frames):
        missing = [pf for pf in sorted_frames if pf not in decoded]
        raise RuntimeError(
            f"Premature EOF decoding {video_path}: missing {len(missing)} frames "
            f"(first missing={missing[0]}, last={missing[-1]})"
        )
    return decoded


def pack_db_qa_media_bundle(
    records: Sequence[DbQaRecord],
    raw_video_dir: Path,
    output_dir: Path,
    *,
    allowed_splits: Sequence[str] = ("train",),
    jpeg_quality: int = 92,
    verify_media_sha256: bool = True,
) -> dict[str, Any]:
    """Pack unique DbQaRecord variants into a portable, SHA-256 pinned media bundle.

    Decodes each (clip_id, camera_id) in one forward pass using per-camera physical
    frame origins, tiles 3-cam horizontal and 4-cam 2x2 frames, and stores JPEG-encoded
    arrays under output_dir/media/. Never includes test split records.
    """
    allowed_set = set(allowed_splits)
    if "test" in allowed_set:
        raise ValueError("test split is strictly forbidden in media bundles")
    for rec in records:
        if rec.split not in allowed_set:
            raise ValueError(
                f"Record {rec.variant_id} has split={rec.split!r}, allowed={sorted(allowed_set)}"
            )

    if output_dir.exists():
        raise FileExistsError(output_dir)
    media_dir = output_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    # Deduplicate by variant_id while preserving deterministic order.
    unique_records: dict[str, DbQaRecord] = {}
    for rec in records:
        unique_records.setdefault(rec.variant_id, rec)
    ordered_unique = [unique_records[k] for k in sorted(unique_records.keys())]

    # Verify pinned media hashes once per camera if present.
    verified_cam_hashes: dict[str, str] = {}
    if verify_media_sha256:
        for rec in ordered_unique:
            for cam, expected_sha in rec.media_sha256.items():
                if cam not in verified_cam_hashes:
                    mp4 = raw_video_dir / f"{cam}.mp4"
                    if not mp4.is_file():
                        raise FileNotFoundError(f"Missing raw camera video: {mp4}")
                    verified_cam_hashes[cam] = sha256_file_stream(mp4)
                if verified_cam_hashes[cam] != expected_sha:
                    raise ValueError(
                        f"Media SHA-256 mismatch for {cam}: "
                        f"expected {expected_sha}, got {verified_cam_hashes[cam]}"
                    )

    # Group by clip_id so each camera MP4 is seeked once per clip.
    by_clip: dict[str, list[DbQaRecord]] = defaultdict(list)
    for rec in ordered_unique:
        by_clip[rec.clip_id].append(rec)

    entries: dict[str, dict[str, Any]] = {}
    total_bytes = 0

    for clip_id in sorted(by_clip.keys()):
        clip_recs = by_clip[clip_id]
        needed_by_cam: dict[str, set[int]] = defaultdict(set)
        fps_by_cam: dict[str, float] = {}
        for rec in clip_recs:
            for cam in rec.window.camera_ids:
                origin = rec.window.camera_origins[cam]
                fps_by_cam[cam] = origin.source_fps
                span_lo, span_hi = rec.window.camera_physical_frame_spans[cam]
                for f in rec.window.sample_frames:
                    pf = origin.source_frame_start + f
                    if not (span_lo <= pf < span_hi):
                        raise ValueError(
                            f"Physical frame {pf} for {clip_id}/{cam} outside [{span_lo}, {span_hi})"
                        )
                    needed_by_cam[cam].add(pf)

        decoded_by_cam: dict[str, dict[int, Image.Image]] = {}
        for cam in sorted(needed_by_cam.keys()):
            mp4 = raw_video_dir / f"{cam}.mp4"
            if not mp4.is_file():
                raise FileNotFoundError(f"Missing raw camera video: {mp4}")
            decoded_by_cam[cam] = _decode_camera_frames_batch(
                mp4,
                source_fps=fps_by_cam[cam],
                needed_phys_frames=sorted(needed_by_cam[cam]),
            )

        for rec in clip_recs:
            win = rec.window
            cell_w, cell_h = win.cell_size
            num_videos = video_item_count(len(win.camera_ids), win.layout)
            per_video_jpegs: list[list[bytes]] = [[] for _ in range(num_videos)]
            for f in win.sample_frames:
                cam_arrays = []
                for cam in win.camera_ids:
                    pf = win.camera_origins[cam].source_frame_start + f
                    img = decoded_by_cam[cam][pf].resize(
                        (cell_w, cell_h), Image.Resampling.BILINEAR
                    )
                    cam_arrays.append(np.asarray(img, dtype=np.uint8))
                composed = compose_multiview_frame(cam_arrays, win.layout)
                for v_idx in range(num_videos):
                    per_video_jpegs[v_idx].append(
                        _encode_jpeg_bytes(composed[v_idx], quality=jpeg_quality)
                    )

            rel_name = f"media/{_safe_filename(rec.variant_id)}"
            out_file = output_dir / rel_name
            first_frame = win.sample_frames[0]
            indices = np.array(
                [f - first_frame for f in win.sample_frames], dtype=np.int64
            )
            save_dict: dict[str, Any] = {
                "fps": np.array(float(win.fps), dtype=np.float64),
                "frame_indices": indices,
                "num_videos": np.array(num_videos, dtype=np.int64),
            }
            for v_idx in range(num_videos):
                save_dict[f"video_{v_idx}"] = np.array(
                    per_video_jpegs[v_idx], dtype=object
                )
            np.savez(out_file, **save_dict)
            file_bytes = out_file.stat().st_size
            total_bytes += file_bytes
            entries[rec.variant_id] = {
                "path": rel_name,
                "sha256": sha256_file_stream(out_file),
                "bytes": file_bytes,
                "num_videos": num_videos,
                "num_frames": len(win.sample_frames),
                "composed_size": list(win.composed_size),
                "layout": win.layout,
                "split": rec.split,
            }

    manifest = {
        "schema_version": "event_vlm.db_qa_media_bundle.v1",
        "allowed_splits": sorted(allowed_set),
        "unique_variants": len(entries),
        "total_bytes": total_bytes,
        "jpeg_quality": jpeg_quality,
        "entries": entries,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest["manifest_sha256"] = sha256_file_stream(manifest_path)
    return manifest


def load_bundled_video_payloads(
    record: DbQaRecord,
    bundle_dir: Path,
    manifest: dict[str, Any],
) -> tuple[VideoFrames, ...]:
    """Load and SHA-256 verify layout-composed VideoFrames from a packed bundle."""
    entry = manifest["entries"].get(record.variant_id)
    if entry is None:
        raise KeyError(f"variant_id {record.variant_id} not found in media bundle")
    npz_path = bundle_dir / entry["path"]
    actual_sha = sha256_file_stream(npz_path)
    if actual_sha != entry["sha256"]:
        raise ValueError(
            f"Bundle file SHA-256 mismatch for {record.variant_id}: "
            f"expected {entry['sha256']}, got {actual_sha}"
        )
    with np.load(npz_path, allow_pickle=True) as data:
        fps = float(data["fps"].item())
        indices = tuple(int(x) for x in data["frame_indices"].tolist())
        num_videos = int(data["num_videos"].item())
        expected_videos = video_item_count(
            len(record.window.camera_ids), record.window.layout
        )
        if num_videos != expected_videos:
            raise ValueError(
                f"Bundle num_videos={num_videos} disagrees with layout "
                f"{record.window.layout!r} ({expected_videos})"
            )
        payloads: list[VideoFrames] = []
        for v_idx in range(num_videos):
            jpegs = data[f"video_{v_idx}"]
            frames = np.stack([_decode_jpeg_bytes(bytes(raw)) for raw in jpegs])
            payloads.append(VideoFrames(frames, fps=fps, frame_indices=indices))
        return tuple(payloads)
