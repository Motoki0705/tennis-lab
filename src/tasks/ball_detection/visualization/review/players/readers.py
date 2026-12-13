"""Convert saved tracks to frame-major overlays without inventing poses."""

from __future__ import annotations

from typing import Any

import numpy as np


def raw_people(data: dict[str, Any]) -> dict[str, Any]:
    ids = data["track_ids"]
    frames = len(data["pts"])
    payload = {
        "player_ids": np.asarray([f"raw_{i}" for i in ids]),
        "boxes_xyxy": data["boxes"].transpose(1, 0, 2),
        "observed": (data["detection_rows"] >= 0).T,
        "raw_track_ids": np.broadcast_to(ids, (frames, len(ids))),
        "detection_rows": data["detection_rows"].T,
    }
    if "keypoints" in data:
        payload["keypoints"] = data["keypoints"].transpose(1, 0, 2, 3)
    return payload


def frame_people(
    data: dict[str, Any], frame: int, breaks: Any, *, trail_length: int = 20
) -> list[dict[str, Any]]:
    people = []
    for person in np.flatnonzero(data["observed"][frame]):
        box = data["boxes_xyxy"][frame, person]
        trail = []
        for previous in range(frame, max(-1, frame - trail_length), -1):
            if not data["observed"][previous, person]:
                break
            xyxy = data["boxes_xyxy"][previous, person]
            trail.append([float((xyxy[0] + xyxy[2]) / 2), float(xyxy[3])])
            if breaks[previous]:
                break
        people.append(
            {
                "id": str(data["player_ids"][person]),
                "raw_track_id": int(data["raw_track_ids"][frame, person]),
                "box": box.tolist(),
                "keypoints": data["keypoints"][frame, person].tolist()
                if "keypoints" in data
                else None,
                "trail": trail[::-1],
            }
        )
    return people
