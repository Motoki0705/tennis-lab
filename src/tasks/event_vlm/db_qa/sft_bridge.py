"""Bridge DbQaRecord into VLM chat messages, tiled video payloads, and M2 SFT encoding."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from src.tasks.event_vlm.camera_layout import compose_multiview_frame, video_item_count
from src.tasks.event_vlm.vlm_inputs import VideoFrames

from .schema import AnswerSpec, DbQaRecord


def format_assistant_answer(spec: AnswerSpec) -> str:
    """Render the canonical assistant target string for SFT supervision."""
    if spec.answer_type == "contact_a1":
        return json.dumps(spec.value, ensure_ascii=False, separators=(",", ":"))
    if spec.answer_type == "enum":
        return str(spec.value)
    if spec.answer_type == "integer":
        return str(int(spec.value))
    if spec.answer_type == "seconds":
        return f"{float(spec.value):.3f}"
    raise ValueError(f"Unsupported answer_type: {spec.answer_type}")


def build_db_qa_messages(record: DbQaRecord) -> list[dict[str, Any]]:
    """Build multimodal user chat messages matching the record's camera layout."""
    num_videos = video_item_count(len(record.window.camera_ids), record.window.layout)
    return [
        {
            "role": "user",
            "content": [
                *({"type": "video"} for _ in range(num_videos)),
                {"type": "text", "text": record.question},
            ],
        }
    ]


def build_video_payloads_from_camera_frames(
    record: DbQaRecord,
    per_frame_camera_rgb: Sequence[Sequence[np.ndarray]],
) -> tuple[VideoFrames, ...]:
    """Compose per-frame camera RGB arrays into VideoFrames according to record.window.layout."""
    window = record.window
    if len(per_frame_camera_rgb) != len(window.sample_frames):
        raise ValueError(
            f"Expected {len(window.sample_frames)} frames, got {len(per_frame_camera_rgb)}"
        )
    composed_frames = [
        compose_multiview_frame(cam_imgs, window.layout)
        for cam_imgs in per_frame_camera_rgb
    ]
    num_videos = video_item_count(len(window.camera_ids), window.layout)
    first_frame = window.sample_frames[0]
    indices = tuple(frame - first_frame for frame in window.sample_frames)
    return tuple(
        VideoFrames(
            np.stack([frame_tuple[i] for frame_tuple in composed_frames]),
            fps=float(window.fps),
            frame_indices=indices,
        )
        for i in range(num_videos)
    )


def build_synthetic_video_payloads(record: DbQaRecord) -> tuple[VideoFrames, ...]:
    """Create zero-filled RGB VideoFrames with exact layout/dimensions for tokenizer tests."""
    cell_w, cell_h = record.window.cell_size
    n_cams = len(record.window.camera_ids)
    n_frames = len(record.window.sample_frames)
    per_frame: list[list[np.ndarray[Any, Any]]] = [
        [np.zeros((cell_h, cell_w, 3), dtype=np.uint8) for _ in range(n_cams)]
        for _ in range(n_frames)
    ]
    return build_video_payloads_from_camera_frames(record, per_frame)


def decode_raw_video_payloads(
    record: DbQaRecord,
    raw_video_dir: Path,
) -> tuple[VideoFrames, ...]:
    """Decode sampled frames directly from raw multi-camera MP4s and tile by layout."""
    import av
    from PIL import Image

    window = record.window
    cell_w, cell_h = window.cell_size
    target_global_secs = [
        window.start_global_sec + rel_s for rel_s in window.sample_relative_sec
    ]

    per_cam_frames: list[list[np.ndarray]] = []
    for cam_id in window.camera_ids:
        video_path = raw_video_dir / f"{cam_id}.mp4"
        if not video_path.is_file():
            raise FileNotFoundError(f"Missing raw camera video: {video_path}")
        decoded: list[np.ndarray] = []
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            time_base = stream.time_base
            if time_base is None:
                raise ValueError(f"Video stream missing time_base: {video_path}")
            seek_sec = max(0.0, target_global_secs[0] - 1.0)
            container.seek(int(seek_sec / float(time_base)), stream=stream)
            target_idx = 0
            last_rgb: np.ndarray | None = None
            for frame in container.decode(video=0):
                if frame.pts is None:
                    continue
                sec = float(frame.pts * time_base)
                rgb = np.asarray(
                    frame.to_image().resize((cell_w, cell_h), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )
                last_rgb = rgb
                while target_idx < len(target_global_secs) and sec >= target_global_secs[target_idx] - 1e-4:
                    decoded.append(rgb)
                    target_idx += 1
                if target_idx >= len(target_global_secs):
                    break
            while target_idx < len(target_global_secs):
                if last_rgb is None:
                    raise RuntimeError(
                        f"Failed to decode any frame for {record.question_id} ({cam_id})"
                    )
                decoded.append(last_rgb)
                target_idx += 1
        per_cam_frames.append(decoded)

    per_frame_camera_rgb = [
        [per_cam_frames[cam_idx][frame_idx] for cam_idx in range(len(window.camera_ids))]
        for frame_idx in range(len(target_global_secs))
    ]
    return build_video_payloads_from_camera_frames(record, per_frame_camera_rgb)
