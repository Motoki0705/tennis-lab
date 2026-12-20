"""Index complete presentation windows without training or sampling state."""

from __future__ import annotations

from bisect import bisect_right
from itertools import accumulate

from omegaconf import DictConfig

from src.tasks.ball_detection.configuration import BallRuntimePaths
from src.tasks.ball_detection.data.augmentation.spatial import BallDetectionAugmentation
from src.tasks.ball_detection.data.dataset import (
    BallDetectionDataset,
    WindowFrame,
    WindowFrames,
)
from src.tasks.ball_detection.data.datasets.reader import BallDataset, open_dataset
from src.tasks.ball_detection.data.selection import SelectedClip
from src.tasks.ball_detection.data.teacher import preview_pseudo_labels, teacher


class PreviewDataset(BallDetectionDataset):
    def __init__(
        self,
        config: DictConfig,
        *,
        augmentation: BallDetectionAugmentation | None = None,
    ) -> None:
        super().__init__(config=config, augmentation=augmentation)
        root = BallRuntimePaths.from_config(config).data(config.preview.dataset_dir)
        self.dataset: BallDataset = open_dataset(root)
        # Each clip has its own evaluation namespace, so row IDs are local.
        self.clips = tuple(
            SelectedClip(
                clip,
                config.preview.split,
                first_row=0,
                pseudo_labels=preview_pseudo_labels(clip.dataset),
            )
            for clip in self.dataset.split_clips(config.preview.split)
            if clip.frame_count >= self.num_frames
        )
        self.starts: tuple[int, ...] = tuple(
            accumulate(
                (clip.metadata.frame_count - self.num_frames + 1 for clip in self.clips),
                initial=0,
            )
        )

    def __len__(self) -> int:
        return self.starts[-1]

    def _selection(self, index: int) -> tuple[SelectedClip, int]:
        if not 0 <= index < len(self):
            raise IndexError("Preview index outside the selected split")
        clip = bisect_right(self.starts, index) - 1
        return self.clips[clip], index - self.starts[clip]

    def window(self, index: int) -> tuple[str, int]:
        selected, start = self._selection(index)
        return selected.metadata.clip_id, start

    def endpoints(self, index: int) -> bool:
        selected, _ = self._selection(index)
        return bool(selected.endpoints)

    def read_window(self, index: int) -> WindowFrames:
        selected, start = self._selection(index)
        key = selected.metadata.clip_id
        clip = self.dataset.read_clip(key)
        self.dataset.verify_shard(key)
        meta = clip.metadata
        frames = []
        for i in range(start, start + self.num_frames):
            row = clip[i]
            target = teacher(
                row,
                entry="convnext",
                policy="observed_only",
                endpoints=selected.endpoints,
                pseudo_labels=selected.pseudo_labels,
            )
            frames.append(
                WindowFrame(
                    image_bgr=row.image.read_bgr(),
                    points=target.points,
                    supervised=bool(target.heatmap_weight),
                    frame_id=i,
                    observed_xy=target.observed_xy,
                )
            )
        return WindowFrames(
            frames=tuple(frames),
            original_size=meta.image_size,
            window_id=f"{key}:{start}",
            source=selected.source,
            namespace=key,
            camera=meta.camera_id or "",
            source_scale=selected.xy_scale,
            endpoints=selected.endpoints,
            window_start=start,
        )
