"""Shared event facts for two-frame Meiji clips."""

from typing import Any


def match_events(clip: str, fps: float, cameras: dict[str, str]) -> dict[str, Any]:
    return {
        "clip_id": clip,
        "created_by": "reviewer",
        "fps": fps,
        "num_frames": 2,
        "media_sha256": cameras,
        "player_hint_camera": "cam0",
        "notes": "",
        "unlabelable": [],
        "events": [
            {
                "id": "e1",
                "frame": 0,
                "kind": "bounce",
                "subtype": "bounce",
                "frame_uncertainty": 0,
                "status": "certain",
                "cameras": list(cameras),
                "evidence": "Bounce at 0.",
                "source_event_id": "e1",
                "review_source": "visual",
                "old_kind": "bounce",
                "old_subtype": None,
                "old_in_point": True,
            }
        ],
        "excluded_events": [
            {
                "id": "e2",
                "frame": 0,
                "reason": "Other court.",
                "source_event_id": "e2",
                "old_kind": "shot",
                "old_subtype": None,
            },
            {
                "id": "e3",
                "frame": 1,
                "reason": "No cameras confirmed.",
                "source_event_id": "e3",
                "old_kind": "shot",
                "old_subtype": None,
                "cameras_checked": [],
            },
        ],
        "point_outcome": {
            "created_by": "reviewer",
            "terminal_cause": "unknown",
            "serve_attempts": [],
            "serve_observations": [],
            "protocol": "review",
            "point_key": "p1",
            "match_point_key": "p1",
            "cause_detail": None,
            "undetermined_reason": "Insufficient evidence",
            "deciding_contact_event_id": None,
            "deciding_contact_side": None,
            "winner_side": 1,
            "winner_team": "A",
            "terminal_event_id": None,
            "terminal_frame": None,
            "terminal_time_s": None,
            "confidence": "low",
            "rationale": "",
            "evidence": {"cameras": [], "frames": []},
            "winner_consistency": "consistent",
        },
    }
