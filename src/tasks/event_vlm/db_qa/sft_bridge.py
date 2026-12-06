"""Bridge DbQaRecord into VLM chat messages, camera-synced video payloads, and M2 SFT encoding."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from src.tasks.event_vlm.camera_layout import compose_multiview_frame, video_item_count
from src.tasks.event_vlm.schema import ContactLabel, require_training_split
from src.tasks.event_vlm.sft.adapters import (
    ChatTokens,
    EncodedChat,
    ModelAdapter,
    SequenceTooLong,
)
from src.tasks.event_vlm.vlm_inputs import VideoFrames

from .schema import AnswerSpec, DbQaRecord


def sha256_file_stream(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Stream-hash a potentially large MP4 file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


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
    per_frame_camera_rgb: Sequence[Sequence[np.ndarray[Any, Any]]],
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


def encode_db_qa_for_sft(
    record: DbQaRecord,
    adapter: ModelAdapter,
    videos: Sequence[VideoFrames],
    *,
    max_length: int | None = None,
    enable_thinking: bool = False,
    contact_tool: bool = False,
) -> EncodedChat:
    """Encode a train-only DbQaRecord into the shared EncodedChat SFT contract.

    Can be mixed directly with A1 Example EncodedChats in pack_chats().
    """
    require_training_split(record.split)
    expected_videos = video_item_count(len(record.window.camera_ids), record.window.layout)
    if len(videos) != expected_videos:
        raise ValueError(
            f"{record.variant_id} expects {expected_videos} video item(s) for layout "
            f"{record.window.layout!r}, got {len(videos)}"
        )
    limit = adapter.inputs.context_length if max_length is None else max_length
    if not 1 <= limit <= adapter.inputs.context_length:
        raise ValueError("Token budget must be within the model context length")

    messages = build_db_qa_messages(record)
    assistant_text = format_assistant_answer(record.answer)
    if contact_tool and record.answer.answer_type == "contact_a1":
        label = ContactLabel.model_validate(record.answer.value)
        batch = adapter.inputs.encode_contact_chat(
            messages,
            videos=videos,
            label=label,
            enable_thinking=enable_thinking,
        )
    else:
        batch = adapter.inputs.encode_chat(
            messages,
            videos=videos,
            assistant_text=assistant_text,
            enable_thinking=enable_thinking,
        )

    counts = adapter.inputs.count_tokens(batch)
    if counts.total_tokens > limit:
        raise SequenceTooLong(
            f"{record.variant_id} requires {counts.total_tokens} tokens, budget is {limit}"
        )
    labels = batch.get("labels")
    if labels is None:
        raise ValueError(f"{record.variant_id} encoded without supervision labels")
    supervised = int((labels != -100).sum().item())
    if supervised < 2:
        raise ValueError(
            f"{record.variant_id} has fewer than 2 supervised tokens ({supervised})"
        )
    return EncodedChat(
        candidate_id=record.variant_id,
        model_revision=adapter.inputs.spec.revision,
        model_context=adapter.inputs.context_length,
        batch=batch,
        tokens=ChatTokens(
            counts.total_tokens,
            counts.image_tokens,
            counts.video_tokens,
            counts.total_tokens - counts.visual_tokens - supervised,
            supervised,
        ),
    )


def decode_raw_video_payloads(
    record: DbQaRecord,
    raw_video_dir: Path,
    *,
    verify_media_sha256: bool = True,
) -> tuple[VideoFrames, ...]:
    """Decode synchronized frames from raw multi-camera MP4s using per-camera physical origins.

    Uses each camera's CameraOriginSpec (source_frame_start + sample_frame) / source_fps
    to align cameras despite different recording offsets, verifies media_sha256 when
    pinned, and raises RuntimeError on premature EOF instead of duplicating frames.
    """
    import av
    from PIL import Image

    window = record.window
    cell_w, cell_h = window.cell_size

    per_cam_frames: list[list[np.ndarray[Any, Any]]] = []
    for cam_id in window.camera_ids:
        origin = window.camera_origins[cam_id]
        span_lo, span_hi = window.camera_physical_frame_spans[cam_id]
        video_path = raw_video_dir / f"{cam_id}.mp4"
        if not video_path.is_file():
            raise FileNotFoundError(f"Missing raw camera video: {video_path}")
        if verify_media_sha256 and cam_id in record.media_sha256:
            actual_sha = sha256_file_stream(video_path)
            if actual_sha != record.media_sha256[cam_id]:
                raise ValueError(
                    f"Media SHA-256 mismatch for {video_path}: "
                    f"expected {record.media_sha256[cam_id]}, got {actual_sha}"
                )

        target_phys_frames = [
            origin.source_frame_start + f for f in window.sample_frames
        ]
        for pf in target_phys_frames:
            if not (span_lo <= pf < span_hi):
                raise ValueError(
                    f"Physical frame {pf} for {cam_id} outside verified span "
                    f"[{span_lo}, {span_hi})"
                )
        target_local_secs = [pf / origin.source_fps for pf in target_phys_frames]

        decoded: list[np.ndarray[Any, Any]] = []
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            time_base = stream.time_base
            if time_base is None:
                raise ValueError(f"Video stream missing time_base: {video_path}")
            seek_sec = max(0.0, target_local_secs[0] - 1.0)
            container.seek(int(seek_sec / float(time_base)), stream=stream)
            target_idx = 0
            half_frame_tol = 0.5 / origin.source_fps
            for frame in container.decode(video=0):
                if frame.pts is None:
                    continue
                sec = float(frame.pts * time_base)
                if sec + half_frame_tol < target_local_secs[target_idx]:
                    continue
                rgb = np.asarray(
                    frame.to_image().resize((cell_w, cell_h), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )
                while (
                    target_idx < len(target_local_secs)
                    and sec + half_frame_tol >= target_local_secs[target_idx]
                ):
                    decoded.append(rgb)
                    target_idx += 1
                if target_idx >= len(target_local_secs):
                    break

        if len(decoded) != len(target_local_secs):
            raise RuntimeError(
                f"Premature EOF decoding {video_path} for {record.question_id}: "
                f"decoded {len(decoded)}/{len(target_local_secs)} frames "
                f"(last requested local_sec={target_local_secs[-1]:.3f}s)"
            )
        per_cam_frames.append(decoded)

    per_frame_camera_rgb = [
        [per_cam_frames[cam_idx][frame_idx] for cam_idx in range(len(window.camera_ids))]
        for frame_idx in range(len(window.sample_frames))
    ]
    return build_video_payloads_from_camera_frames(record, per_frame_camera_rgb)
