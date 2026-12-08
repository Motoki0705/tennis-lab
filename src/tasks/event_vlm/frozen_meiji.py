"""Identifiers in the fixed Meiji replay, short windows and SFT release."""

from src.tennis_scene.match_layout import split_match_clip_id

MATCH_ID = "match_001"
RECORDING_ID = "video_000"
_CLIP_NAMES = frozenset(f"clip_{number:03d}" for number in range(69))
_RECORDING_CAMERAS = {f"{RECORDING_ID}/cam{number}": f"cam{number}" for number in range(4)}


def frozen_clip_id(clip_id: str) -> str:
    match_id, name = split_match_clip_id(clip_id)
    if match_id != MATCH_ID or name not in _CLIP_NAMES:
        raise ValueError(f"No fixed Meiji clip mapping for {clip_id}")
    return f"{RECORDING_ID}/{name}"


def frozen_recording_camera(recording_id: str) -> str:
    if recording_id not in _RECORDING_CAMERAS:
        raise ValueError(f"No fixed Meiji recording mapping for {recording_id}")
    return _RECORDING_CAMERAS[recording_id]
