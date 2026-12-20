"""ConvNeXt windows over ordered training inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from src.tasks.ball_detection.data.augmentation.spatial import BallDetectionAugmentation
from src.tasks.ball_detection.data.dataset import (
    BallDetectionDataset,
    WindowFrame,
    WindowFrames,
)
from src.tasks.ball_detection.data.datasets.contracts import Split
from src.tasks.ball_detection.data.datasets.reader import ImageRef
from src.tasks.ball_detection.data.selection import TrainingInputs
from src.tasks.ball_detection.data.teacher import Teacher, teacher

if TYPE_CHECKING:
    from omegaconf import DictConfig


@dataclass(frozen=True, slots=True)
class Window:
    clip_id: str
    start: int


class SequenceDataset(BallDetectionDataset):
    """Train/test retain windows with supervision. Val covers every frame."""

    def __init__(
        self,
        inputs: TrainingInputs,
        split: Split,
        *,
        stride: int,
        config: DictConfig,
        augmentation: BallDetectionAugmentation | None = None,
    ) -> None:
        super().__init__(config=config, augmentation=augmentation)
        self.inputs = inputs
        self.windows: list[Window] = []
        self.stats: dict[str, dict[str, int]] = {}
        self.frames: dict[str, tuple[tuple[ImageRef, Teacher], ...]] = {}
        length = self.num_frames
        if stride <= 0 or split not in {"train", "val", "test"}:
            raise ValueError("Expected a positive stride and an explicit split")
        if split == "val" and stride > length:
            raise ValueError("Validation stride cannot leave gaps between windows")
        for key, selected in inputs.clips.items():
            if selected.split != split:
                continue
            clip = inputs.read_clip(key)
            counts = self.stats.setdefault(
                selected.source,
                dict(
                    clips=0,
                    clips_shorter_than_window=0,
                    frames=0,
                    supervised_frames=0,
                    windows=0,
                    windows_without_supervision=0,
                ),
            )
            counts["clips"] += 1
            counts["frames"] += len(clip)
            frames = tuple(
                (
                    s.image,
                    teacher(
                        s,
                        entry="convnext",
                        policy=inputs.selection.teacher,
                        endpoints=selected.endpoints,
                        pseudo_labels=selected.pseudo_labels,
                    ),
                )
                for s in clip
            )
            cumulative = np.r_[
                0, np.cumsum([t.heatmap_weight for _, t in frames], dtype=np.int64)
            ]
            counts["supervised_frames"] += int(cumulative[-1])
            if len(clip) < length:
                if split == "val":
                    raise ValueError(
                        f"{key}: validation clip is shorter than the model window"
                    )
                counts["clips_shorter_than_window"] += 1
                continue
            starts = list(range(0, len(clip) - length + 1, stride))
            if split == "val" and starts[-1] != len(clip) - length:
                starts.append(len(clip) - length)
            self.frames[key] = frames
            for start in starts:
                if cumulative[start + length] == cumulative[start]:
                    counts["windows_without_supervision"] += 1
                    if split != "val":
                        continue
                self.windows.append(Window(key, start))
                counts["windows"] += 1
        if not self.windows:
            raise RuntimeError(f"No supervised {split} windows in selected datasets")

    def __len__(self) -> int:
        return len(self.windows)

    def source_of(self, index: int) -> str:
        source: str = self.inputs.clips[self.windows[index].clip_id].source
        return source

    def read_window(self, index: int) -> WindowFrames:
        window = self.windows[index]
        key, start = window.clip_id, window.start
        clip = self.inputs.clips[key]
        first = clip.first_row + start
        frames = tuple(
            WindowFrame(
                image.read_bgr(),
                target.points,
                bool(target.heatmap_weight),
                first + i,
                target.observed_xy,
            )
            for i, (image, target) in enumerate(
                self.frames[key][start : start + self.num_frames]
            )
        )
        return WindowFrames(
            frames=frames,
            original_size=clip.metadata.image_size,
            window_id=f"{key}:{start}",
            source=clip.source,
            namespace="store",
            camera=clip.metadata.camera_id or "",
            source_scale=clip.xy_scale,
            endpoints=clip.endpoints,
            window_start=first,
        )
