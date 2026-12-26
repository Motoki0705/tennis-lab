"""Read the exact JPEG and all recorded observations for a scene frame."""

from threading import Lock
from typing import Literal, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from src.tasks.ball_detection.data.datasets.observations import scored
from src.tasks.ball_detection.data.datasets.reader import (
    BallDataset,
    BallSample,
    CameraClip,
)
from src.tasks.ball_detection.data.types import FrameLabel


class StoreSceneFrames:
    # Several prefetched frames may be the first to access the same JPEG file.
    _verification = Lock()
    mode: Literal["temporal"] = "temporal"

    def __init__(self, store: BallDataset, clip: CameraClip) -> None:
        self.store = store
        self.clip = clip

    @property
    def frames(self) -> int:
        return len(self.clip)

    def _sample(self, index: int) -> BallSample:
        if type(index) is not int:
            raise ValueError("Frame index must be an int")
        if not 0 <= index < self.frames:
            raise IndexError(f"Clip has no frame {index}")
        return self.clip[index]

    def name(self, index: int) -> str:
        return f"{self._sample(index).clip_id}:{index}"

    def original_size(self, index: int) -> tuple[int, int]:
        width, height = self._sample(index).image_size
        return width, height

    def _check_shard(self) -> None:
        shard = self.store.root / self.clip.metadata.shard
        if not shard.resolve().is_relative_to(self.store.root):
            raise ValueError(f"Shard {shard} resolves outside the dataset root")
        with self._verification:
            self.store.verify_shard(self.clip.metadata.clip_id)

    def read_jpeg(self, index: int) -> bytes:
        self._check_shard()
        jpeg: bytes = self._sample(index).image.read_jpeg()
        return jpeg

    def read_rgb(self, index: int) -> NDArray[np.uint8]:
        self._check_shard()
        return cast(
            NDArray[np.uint8],
            cv2.cvtColor(self._sample(index).image.read_bgr(), cv2.COLOR_BGR2RGB),
        )

    def labels(self, index: int) -> tuple[FrameLabel, ...]:
        return tuple(
            FrameLabel(
                x=point.xy_image[0] if point.xy_image else 0.0,
                y=point.xy_image[1] if point.xy_image else 0.0,
                visibility=float(point.xy_image is not None),
                instance_id=point.track_id or "",
                state=point.kind,
            )
            for point in self._sample(index).balls
        )

    def annotated(self, index: int) -> bool:
        annotated: bool = self._sample(index).annotated
        return annotated

    def supervised(self, index: int) -> bool:
        supervised: bool = scored(self._sample(index))
        return supervised
