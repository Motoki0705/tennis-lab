"""Shape, type and observation-mask invariants for approved player poses."""

from typing import Any

import numpy as np


def validate_observations(arrays: dict[str, Any], frames: int) -> None:
    people = len(arrays["player_ids"])
    if arrays["player_ids"].ndim != 1:
        raise ValueError("Player identities must have one axis")
    expected = {
        "boxes_xyxy": (frames, people, 4),
        "keypoints": (frames, people, 17, 3),
        "observed": (frames, people),
        "raw_track_ids": (frames, people),
        "detection_rows": (frames, people),
    }
    for name, shape in expected.items():
        if arrays[name].shape != shape:
            raise ValueError(f"Pose axis mismatch: {name}")
    if (
        not np.isfinite(arrays["keypoints"]).all()
        or not np.isfinite(arrays["boxes_xyxy"]).all()
    ):
        raise ValueError("Nonfinite pose coordinates")
    if (
        arrays["observed"].dtype != np.bool_
        or arrays["detection_rows"].dtype != np.int64
        or arrays["raw_track_ids"].dtype != np.int64
    ):
        raise ValueError("Pose observation masks and origins have invalid dtypes")
    if len(np.unique(arrays["player_ids"])) != people:
        raise ValueError("Player identities must be unique")
    absent = ~arrays["observed"]
    if (
        (arrays["keypoints"][absent] != 0).any()
        or (arrays["boxes_xyxy"][absent] != 0).any()
        or (arrays["raw_track_ids"][absent] != -1).any()
        or (arrays["detection_rows"][absent] != -1).any()
        or (arrays["detection_rows"][~absent] < 0).any()
        or (arrays["raw_track_ids"][~absent] < 1).any()
    ):
        raise ValueError("Missing pose observations must stay explicitly masked")
    seen = arrays["observed"]
    if len(np.unique(arrays["detection_rows"][seen])) != int(seen.sum()):
        raise ValueError("Real detection rows cannot be reused")
    boxes = arrays["boxes_xyxy"][seen]
    if (boxes[:, 2:] <= boxes[:, :2]).any():
        raise ValueError("Observed player boxes must have positive area")
