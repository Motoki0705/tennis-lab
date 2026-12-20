from __future__ import annotations

from typing import Any

import numpy as np

from src.tasks.player_association.evaluation import (
    ClipLabels,
    ReviewedTrack,
    materialize,
)

FRAMES = 20


PEOPLE = {"A": {"role": "player", "description": "a"}, "B": {"role": "player", "description": "b"},
          "X": {"role": "non_player", "description": "adjacent court"}}


def _track(track_id: int, x: float, frames: range = range(FRAMES)) -> ReviewedTrack:
    boxes: np.ndarray = np.zeros((FRAMES, 4), np.float32)
    boxes[:] = (x, 10, x + 20, 60)
    observed: np.ndarray = np.zeros(FRAMES, bool)
    observed[list(frames)] = True
    return ReviewedTrack(track_id, boxes, observed)


def _scene() -> tuple[dict[str, list[ReviewedTrack]], dict[str, dict[int, Any]]]:
    """cam0: A, B, X, and track 4 that follows X until frame 10 and then B (an ID switch)."""
    tracks = {"cam0": [_track(1, 0), _track(2, 100), _track(3, 200), _track(4, 300)],
              "cam1": [_track(1, 0), _track(2, 100)]}
    review: dict[str, dict[int, Any]] = {"cam0": {1: "A", 2: "B", 3: "X", 4: [[0, 10, "X"], [10, 12, None], [12, FRAMES, "B"]]},
              "cam1": {1: "B", 2: "A"}}
    return tracks, review


def _labels() -> ClipLabels:
    tracks, review = _scene()
    return materialize("clip", FRAMES, {"people": PEOPLE, "tracks": review}, tracks, {"source": "test"})
