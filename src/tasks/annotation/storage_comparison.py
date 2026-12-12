"""Native label meaning stays in adapters; measurement lives in the shared layer."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import asdict
from functools import lru_cache
from itertools import accumulate
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from src.tasks.ball_detection.data.datasets.contracts import CLIP_MODEL
from src.tasks.ball_detection.data.datasets.reader import (
    CLIPS_FILE,
    BallDataset,
    CameraClip,
)
from src.tasks.base.annotation.storage.comparison.contracts import StoreSpec
from src.tasks.base.annotation.storage.comparison.sources import StoreReader
from src.tasks.player_detection.data.store import PlayerFrameStore
from src.utils.data.image_record_store import ImageRecordStore


def _array(value: NDArray[np.generic]) -> dict[str, object]:
    # Preserve exact dtype, shape, and NaN payloads without JSON nonfinite values.
    return {
        "dtype": value.dtype.str,
        "shape": list(value.shape),
        "hex": value.tobytes().hex(),
    }


class BallFrames:
    """Address camera clips by cumulative frame count without flattening their labels."""

    def __init__(self, root: Path) -> None:
        with (root / CLIPS_FILE).open("rb") as stream:
            source = CLIP_MODEL.validate_json(stream.readline()).dataset
        self.dataset = BallDataset(root, source)
        self.starts: tuple[int, ...] = tuple(
            accumulate((meta.frame_count for meta in self.dataset.clips), initial=0)
        )
        self.read = lru_cache(maxsize=2)(self.dataset.read_clip)

    @property
    def metadata(self) -> Mapping[str, object]:
        return {
            "dataset": self.dataset.dataset,
            "digest": self.dataset.digest,
            "clips": [meta.model_dump(mode="json") for meta in self.dataset.clips],
            "splits": self.dataset.splits.model_dump(mode="json"),
        }

    @property
    def shards(self) -> tuple[Path, ...]:
        return tuple(self.dataset.root / meta.shard for meta in self.dataset.clips)

    def __len__(self) -> int:
        return self.starts[-1]

    def _row(self, row: int) -> tuple[CameraClip, int]:
        if not 0 <= row < len(self):
            raise IndexError(row)
        index = bisect_right(self.starts, row) - 1
        return self.read(self.dataset.clips[index].clip_id), row - self.starts[index]

    def key(self, row: int) -> str:
        clip, index = self._row(row)
        return f"{clip.metadata.clip_id}:{index}"

    def labels(self, row: int) -> Mapping[str, object]:
        clip, index = self._row(row)
        return dict(
            clip_id=clip.metadata.clip_id,
            frame=clip.rows[index].model_dump(mode="json"),
            info=clip.info.model_dump(mode="json") if clip.info else None,
            events=clip.events.model_dump(mode="json") if clip.events else None,
        )

    def jpeg(self, row: int) -> bytes:
        clip, index = self._row(row)
        return clip[index].image.read_jpeg()

    def rgb(self, row: int) -> NDArray[np.uint8]:
        clip, index = self._row(row)
        return clip[index].image.read_bgr()[:, :, ::-1].copy()


class NativeFrames:
    def __init__(self, store: PlayerFrameStore) -> None:
        self.store = store

    @property
    def metadata(self) -> Mapping[str, object]:
        metadata: Mapping[str, object] = self.store.metadata
        return metadata

    @property
    def shards(self) -> tuple[Path, ...]:
        return tuple(
            self.store.directory / "shards" / f"clip-{clip.index:05d}.bin"
            for clip in self.store.clips
        )

    def __len__(self) -> int:
        return len(self.store)

    def key(self, row: int) -> str:
        result: str = self.store.frame_key(row)
        return result

    def labels(self, row: int) -> Mapping[str, object]:
        store = self.store
        start = int(store.frames["inst_start"][row])
        stop = start + int(store.frames["inst_count"][row])
        result: dict[str, object] = {
            "clip": asdict(store.clip_of(row)),
            "frame": {k: _array(v[row : row + 1]) for k, v in store.frames.items()},
            "instances": {k: _array(v[start:stop]) for k, v in store.instances.items()},
        }
        return result

    def jpeg(self, row: int) -> bytes:
        result: bytes = self.store.read_jpeg(row).tobytes()
        return result

    def rgb(self, row: int) -> NDArray[np.uint8]:
        result: NDArray[np.uint8] = cv2.cvtColor(
            self.store.read_bgr(row), cv2.COLOR_BGR2RGB
        )
        return result


class NativeRecords:
    def __init__(self, store: ImageRecordStore) -> None:
        self.store = store

    @property
    def metadata(self) -> Mapping[str, object]:
        result: Mapping[str, object] = self.store.metadata
        return result

    @property
    def shards(self) -> tuple[Path, ...]:
        return tuple(self.store.paths)

    def __len__(self) -> int:
        return len(self.store)

    def key(self, row: int) -> str:
        return str(row)

    def labels(self, row: int) -> Mapping[str, object]:
        result: Mapping[str, object] = self.store.record(row)
        return result

    def jpeg(self, row: int) -> bytes:
        result: bytes = self.store.jpeg(row)
        return result

    def rgb(self, row: int) -> NDArray[np.uint8]:
        result: NDArray[np.uint8] = self.store.rgb(row)
        return result


def open_store(spec: StoreSpec, root: Path) -> StoreReader:
    if spec.adapter == "image_records":
        if spec.descriptor is None:
            raise ValueError("image_records requires its frozen descriptor")
        return NativeRecords(ImageRecordStore(root, spec.descriptor))
    if spec.descriptor is not None:
        raise ValueError("native frame stores cannot silently ignore a descriptor")
    if spec.adapter == "ball_frames":
        return BallFrames(root)
    if spec.adapter == "player_frames":
        return NativeFrames(PlayerFrameStore(root))
    raise ValueError(f"unknown storage comparison adapter: {spec.adapter}")
