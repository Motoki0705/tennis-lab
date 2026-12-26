"""On-demand navigation and bounded frame access for each source dataset."""

from functools import lru_cache
from threading import RLock
from time import monotonic
from typing import Any

from src.tasks.ball_detection.data.datasets.contracts import ClipMetadata, WebClip
from src.tasks.ball_detection.data.datasets.reader import BallDataset, CameraClip
from src.tasks.ball_detection.dataset_statistics.counts import (
    REVIEW_FILTERS as REVIEW_FILTERS,
)
from src.tasks.ball_detection.dataset_statistics.counts import (
    ClipTotals,
    clip_totals,
    review_frame,
    summarize_dataset,
)


class BallReviewIndex:
    def __init__(self, store: BallDataset) -> None:
        self.store = store
        self._totals: dict[str, ClipTotals] = {}
        self._lock = RLock()
        self._read = lru_cache(maxsize=4)(store.read_clip)
        self._positions = lru_cache(maxsize=4)(self._read_positions)

    def read(self, clip_id: str) -> CameraClip:
        with self._lock:
            return self._read(clip_id)

    def _read_positions(self, clip_id: str) -> dict[str, list[int]]:
        positions: dict[str, list[int]] = {name: [] for name in REVIEW_FILTERS}
        self._totals[clip_id] = clip_totals(self.read(clip_id), positions)
        return positions

    def totals(self, clip_id: str) -> ClipTotals:
        with self._lock:
            if clip_id not in self._totals:
                # Keep scans out of the interactive clip cache.
                self._totals[clip_id] = clip_totals(self.store.read_clip(clip_id))
            return self._totals[clip_id]

    def advance(self, ids: list[str]) -> int:
        """Return the complete prefix. Each request does a bounded slice of work."""
        deadline = monotonic() + 0.35
        for i, clip_id in enumerate(ids):
            if clip_id not in self._totals:
                self.totals(clip_id)
                if monotonic() >= deadline:
                    return i + 1
        return len(ids)

    def overview(self, clip_ids: set[str] | None = None) -> dict[str, Any]:
        clips = tuple(
            c for c in self.store.clips if clip_ids is None or c.clip_id in clip_ids
        )
        if clip_ids is not None and len(clips) != len(clip_ids):
            raise ValueError("Overview contains clips outside the selected dataset")
        result: dict[str, Any] = summarize_dataset(
            self.store, clips, totals_for=self.totals
        )
        result["sources"] = [
            dict(
                id=self.store.dataset,
                clips=len(clips),
                counts=result["counts"],
                splits=result["splits"],
            )
        ]
        if clip_ids is not None:
            result["selection"] = {
                "kind": "pose_approved",
                "parent_clips": len(self.store.clips),
            }
        return result

    def summary(self, clip: ClipMetadata, *, brief: bool = False) -> dict[str, Any]:
        totals = self._totals.get(clip.clip_id) if brief else self.totals(clip.clip_id)
        return dict(
            source=clip.dataset,
            split=self.store.split_of(clip.clip_id),
            group_id=clip.recording_id,
            camera_id=clip.camera_id,
            fps=clip.fps,
            source_width=clip.native_size[0],
            source_height=clip.native_size[1],
            title=clip.title if isinstance(clip, WebClip) else "",
            counts=totals.frames if totals is not None else None,
        )

    def positions(self, clip: ClipMetadata) -> dict[str, list[int]]:
        with self._lock:
            return self._positions(clip.clip_id)

    def frame(self, clip: ClipMetadata, index: int) -> dict[str, Any]:
        return review_frame(self.read(clip.clip_id), index)
