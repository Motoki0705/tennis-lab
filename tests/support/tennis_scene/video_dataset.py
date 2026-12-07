"""Small structured clips shared by match-selection and batch-entry tests."""

from __future__ import annotations

from pathlib import Path

from src.tennis_scene.match_layout import MatchLayout, split_match_clip_id
from src.utils.io import save_json_atomic


def write_clip_metadata(
    match: Path,
    clip_id: str,
    *,
    frames: int = 24,
    cameras: int = 3,
    fps: float = 30.0,
    width: int = 1280,
    height: int = 720,
) -> Path:
    layout = MatchLayout(match)
    match_id, name = split_match_clip_id(clip_id)
    assert layout.match_id == match_id
    if not layout.match_json.is_file():
        save_json_atomic(
            {"schema_version": 1, "created_by": "human", "match_id": match_id},
            layout.match_json,
        )
    ids = [f"cam{i}" for i in range(cameras)]
    videos = [layout.relative(layout.clip_video(name, camera)) for camera in ids]
    save_json_atomic(
        {
            "schema_version": 1,
            "created_by": "human",
            "clip_id": clip_id,
            "fps": fps,
            "num_frames": frames,
            "width": width,
            "height": height,
            "global_start_sec": 0.0,
            "global_end_sec": frames / fps,
            "camera_ids": ids,
            "video_paths": videos,
            "cameras": [
                {
                    "camera_id": camera,
                    "video": video,
                    "source_path": f"raw/{camera}.mp4",
                    "offset_sec": 0.0,
                    "source_fps": fps,
                    "source_frame_start": 0,
                    "source_frame_end": frames - 1,
                    "letterbox": None,
                }
                for camera, video in zip(ids, videos, strict=True)
            ],
            "exported_at": "2026-11-17T00:00:00Z",
        },
        layout.clip_json(name),
    )
    return layout.clip_dir(name)


def add_clip(match: Path, clip_id: str, **options) -> Path:
    clip_dir = write_clip_metadata(match, clip_id, **options)
    media = clip_dir / "media"
    media.mkdir()
    for camera in range(options.get("cameras", 3)):
        (media / f"cam{camera}.mp4").write_bytes(f"{clip_id}/cam{camera}".encode())
    return clip_dir
