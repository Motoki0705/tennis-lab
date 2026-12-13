"""On-demand navigation and bounded frame access for each source dataset."""

from functools import lru_cache
from typing import Any

from src.tasks.ball_detection.data.datasets.contracts import ClipMetadata
from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.dataset_statistics.counts import (
    REVIEW_FILTERS as REVIEW_FILTERS,
)
from src.tasks.ball_detection.dataset_statistics.counts import (
    counts,
    review_frame,
    review_positions,
    summarize_dataset,
)


class BallReviewIndex:
    def __init__(self, store: BallDataset) -> None:
        self.store = store
        self._counts: dict[str, dict[str, int]] = {}
        self.read = lru_cache(maxsize=4)(store.read_clip)

    def overview(self, clip_ids: set[str] | None = None) -> dict[str, Any]:
        clips = tuple(
            c for c in self.store.clips if clip_ids is None or c.clip_id in clip_ids
        )
        if clip_ids is not None and len(clips) != len(clip_ids):
            raise ValueError("Overview contains clips outside the selected dataset")
        result: dict[str, Any] = summarize_dataset(self.store, clips, per_clip=self._counts)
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

    def summary(self, clip: ClipMetadata) -> dict[str, Any]:
        if clip.clip_id not in self._counts:
            self._counts[clip.clip_id] = counts(self.read(clip.clip_id))
        return dict(
            source=clip.dataset,
            split=self.store.split_of(clip.clip_id),
            group_id=clip.recording_id,
            camera_id=clip.camera_id,
            fps=clip.fps,
            source_width=clip.native_size[0],
            source_height=clip.native_size[1],
            counts=self._counts[clip.clip_id],
        )

    def positions(self, clip: ClipMetadata) -> dict[str, list[int]]:
        positions: dict[str, list[int]] = review_positions(self.read(clip.clip_id))
        return positions

    def frame(self, clip: ClipMetadata, index: int) -> dict[str, Any]:
        frame: dict[str, Any] = review_frame(self.read(clip.clip_id), index)
        return frame
