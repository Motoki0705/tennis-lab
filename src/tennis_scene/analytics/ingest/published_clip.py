"""Map the match ID to the namespace of the pinned training assets."""

from src.tennis_scene.match_layout import split_match_clip_id

MATCH_ID = "match_001"
PUBLISHED_VIDEO_ID = "video_000"


def published_clip_id(clip_id: str) -> str:
    """Resolve a match clip for an array saved under the published recording ID."""
    match_id, name = split_match_clip_id(clip_id)
    if match_id != MATCH_ID:
        raise ValueError(f"No published recording mapping for {match_id}")
    return f"{PUBLISHED_VIDEO_ID}/{name}"
