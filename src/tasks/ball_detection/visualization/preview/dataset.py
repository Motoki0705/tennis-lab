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
from src.tasks.ball_detection.data.datasets.observations import is_unknown, scored
from src.tasks.ball_detection.data.datasets.reader import BallDataset, open_dataset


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
        self.clips = tuple(
            clip
            for clip in self.dataset.split_clips(config.preview.split)
            if clip.frame_count >= self.num_frames
        )
        self.starts: tuple[int, ...] = tuple(
            accumulate(
                (clip.frame_count - self.num_frames + 1 for clip in self.clips),
                initial=0,
            )
        )

    def __len__(self) -> int:
        return self.starts[-1]

    def window(self, index: int) -> tuple[str, int]:
        if not 0 <= index < len(self):
            raise IndexError("Preview index outside the selected split")
        clip = bisect_right(self.starts, index) - 1
        return self.clips[clip].clip_id, index - self.starts[clip]

    def read_window(self, index: int) -> WindowFrames:
        key, start = self.window(index)
        clip = self.dataset.read_clip(key)
        meta = clip.metadata
        frames = []
        for i in range(start, start + self.num_frames):
            row = clip[i]
            valid = scored(row, unknown=is_unknown(clip, i))
            points = tuple(
                point.xy_image
                for point in row.balls
                if valid and point.kind == "observed" and point.xy_image is not None
            )
            frames.append(
                WindowFrame(
                    image_bgr=row.image.read_bgr(),
                    points=points,
                    supervised=valid,
                    frame_id=i,
                    observed_xy=points[0] if len(points) == 1 else None,
                )
            )
        return WindowFrames(
            frames=tuple(frames),
            original_size=meta.image_size,
            window_id=f"{key}:{start}",
            source=meta.dataset,
            namespace=key,
            camera=meta.camera_id or "",
            source_scale=meta.image_size[0] / meta.native_size[0],
            window_start=start,
        )
