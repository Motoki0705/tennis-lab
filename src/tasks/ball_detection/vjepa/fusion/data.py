"""Training inputs of both arms: teachers, V-JEPA features and the images behind the CNN features.

The frames of a V-JEPA time step are the two rows of the #4891 input table that
``case.frame`` holds. The CNN runs on the native frame rate, so the window of a
frame is found from its source frame number, never from its row in the table.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from src.tasks.ball_detection.data.datasets.reader import ImageRef, decode_bgr
from src.tasks.ball_detection.data.windows.all_frames import owner_starts
from src.tasks.ball_detection.data.windows.dataset import FrozenBallWindowDataset
from src.tasks.ball_detection.evaluation.top_point.cases import Case
from src.tasks.ball_detection.training.runtime.images import (
    decode_coordinate_jpegs,
    jpeg_decoder_contract,
)
from src.tasks.ball_detection.training.temporal.match_windows import (
    clip_id,
    taught_frames,
)
from src.tasks.ball_detection.vjepa.features import (
    FeatureFile,
    check_version,
    stored_version,
)
from src.tasks.ball_detection.vjepa.fusion.cnn import Levels, WindowPlan, plan_windows
from src.tasks.ball_detection.vjepa.grid import PAIR, Size, to_pairs
from src.tasks.ball_detection.vjepa.mixing import (
    Chunk,
    MixingBuffer,
    Pairs,
    draw,
    load_chunk,
)
from src.tasks.ball_detection.vjepa.targets import PairTargets
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.data.verification import SharedFileVerification

IMAGE_VERIFICATION_SCHEMA = "ball_vjepa_fusion_image_verification.v1"


@dataclass(frozen=True)
class TrainingView:
    """One camera view. The teachers are those of the detector's own training windows."""

    frame: NDArray[np.int64]  # source frame of every 30 Hz step
    targets: PairTargets
    owners: NDArray[np.int64]  # start of the window that owns each source frame
    images: tuple[ImageRef, ...]  # one per source frame


def _shards(windows: Path) -> tuple[FrozenBallWindowDataset, dict[str, tuple[Path, str]]]:
    dataset = FrozenBallWindowDataset(windows, split="train")
    shards = {}
    for record in dataset.records:
        name = record["clip"]["clip_id"]
        shards[name] = dataset.targets[name].images[0].path, record["rgb_shard_sha256"]
    return dataset, shards


def verify_images(windows: Path, *, progress: Callable[[int, int], None] | None = None) -> dict[str, Any]:
    """Hash the training images once, so that training does not do it while it holds the GPU."""
    _, shards = _shards(windows)
    verifier = SharedFileVerification(dict(shards.values()))
    files = {}
    for count, (name, (path, _)) in enumerate(shards.items(), 1):
        files[name] = stored_version(verifier.verify(path))
        if progress is not None:
            progress(count, len(shards))
    return dict(schema=IMAGE_VERIFICATION_SCHEMA, windows_sha256=file_sha256(windows), files=files)


def training_views(windows: Path, verification: Path, cases: Sequence[Case], length: int) -> tuple[TrainingView, ...]:
    """Open the detector's training windows for the views of ``cases``, in their order.

    ``verification`` is the record of ``verify_images`` for the same windows.
    """
    record = json.loads(verification.read_text())
    if (record["schema"], record["windows_sha256"]) != (IMAGE_VERIFICATION_SCHEMA, file_sha256(windows)):
        raise ValueError(f"{verification}: not an image verification of {windows}")
    dataset, shards = _shards(windows)
    if dataset.window_length != length or shards.keys() != {clip_id(case) for case in cases}:
        raise ValueError(f"{windows}: other views or another window length than the detector's")
    views = []
    for case in cases:
        name = clip_id(case)
        check_version(shards[name][0], record["files"].get(name))
        targets, taught = dataset.targets[name], taught_frames(case)
        if not np.array_equal(np.flatnonzero(targets.codes), case.frame[taught]):
            raise ValueError(f"{name}: the training windows teach other frames")
        uv = np.where(taught[:, None], targets.uv[case.frame], np.nan)
        views.append(TrainingView(
            case.frame,
            PairTargets(
                torch.from_numpy(to_pairs(uv, np.nan)).float(), torch.from_numpy(to_pairs(taught, False)),
                int(case.observed.sum()), int((case.observed & ~taught).sum()),
            ),
            owner_starts(0, case.num_frames, length),
            targets.images,
        ))
    return tuple(views)


@dataclass(frozen=True)
class ChunkInput:
    """What one read brings to host memory."""

    pairs: Pairs
    plan: WindowPlan  # wanted frames in the order of ``pairs.valid``
    jpegs: tuple[bytes, ...]  # one per ``plan.frames``


def read_chunk(
    chunk: Chunk, files: Sequence[FeatureFile], views: Sequence[TrainingView], length: int
) -> ChunkInput:
    """One disk access after the other: parallel reads slow this disk down."""
    view = views[chunk.view]
    pairs = load_chunk(chunk, files, [v.targets for v in views])
    steps = (chunk.pairs[:, None] * PAIR + np.arange(PAIR))[pairs.valid.numpy()]
    plan = plan_windows(view.frame[steps], view.owners, length)
    return ChunkInput(pairs, plan, tuple(view.images[frame].read_jpeg() for frame in plan.frames))


def image_decoder(device: torch.device) -> dict[str, Any]:
    """nvJPEG on CUDA, as the detector was trained; OpenCV on the CPU, for checks only."""
    contract: dict[str, Any] = jpeg_decoder_contract("nvjpeg" if device.type == "cuda" else "opencv")
    return contract


def decode_images(jpegs: Sequence[bytes], size: Size, device: torch.device) -> Tensor:
    """uint8 RGB ``[N, 3, H, W]`` on the device."""
    height, width = size
    if device.type == "cuda":
        packed = torch.from_numpy(np.frombuffer(b"".join(jpegs), np.uint8).copy())
        shape = (1, len(jpegs), 3, height, width)
        return decode_coordinate_jpegs(
            dict(jpeg=packed, jpeg_lengths=tuple(map(len, jpegs)), image_shape=shape), device
        )[0]
    images = [decode_bgr(jpeg, (width, height))[..., ::-1].transpose(2, 0, 1) for jpeg in jpegs]
    return torch.from_numpy(np.stack(images))


@dataclass(frozen=True)
class FrameBatch:
    """Single frames with a teacher. ``second`` is their place in the V-JEPA time step."""

    levels: Levels  # BF16 [N, C, h, w] each
    saved: Tensor  # BF16 [N, H, W, D]
    second: Tensor  # int64 [N]
    uv: Tensor  # [N, 2]

    def split(self, size: int) -> list[FrameBatch]:
        parts = [range(start, min(start + size, len(self.uv))) for start in range(0, len(self.uv), size)]
        return [
            FrameBatch(
                tuple(level[part.start:part.stop] for level in self.levels), self.saved[part.start:part.stop],
                self.second[part.start:part.stop], self.uv[part.start:part.stop],
            )
            for part in parts
        ]


class FusionBuffer:
    """The mixing buffer of V-JEPA pairs with the CNN features of their two frames beside it."""

    def __init__(self, capacity: int, grid: tuple[int, int, int], levels: Sequence[tuple[int, int, int]]) -> None:
        self.pairs = MixingBuffer(capacity, grid)
        self.levels = tuple(
            torch.empty((capacity * PAIR, *shape), dtype=torch.bfloat16) for shape in levels
        )

    @property
    def full(self) -> bool:
        return bool(self.pairs.full)

    def insert(self, pairs: Pairs, levels: Levels) -> None:
        """``levels`` holds one row per true entry of ``pairs.valid``, in reading order."""
        slots = self.pairs.insert(pairs)
        rows = (slots[:, None] * PAIR + torch.arange(PAIR))[pairs.valid]
        for ring, level in zip(self.levels, levels, strict=True):
            ring.index_copy_(0, rows, level)

    def allocate(self, frames: int, *, pin: bool) -> FrameBatch:
        """Reusable destination of ``take``."""
        def empty(ring: Tensor) -> Tensor:
            return torch.empty((frames, *ring.shape[1:]), dtype=ring.dtype, pin_memory=pin)

        return FrameBatch(
            tuple(empty(ring) for ring in self.levels), empty(self.pairs.features),
            torch.empty(frames, dtype=torch.int64), torch.empty((frames, 2)),
        )

    def take(self, seed: int, update: int, batch: FrameBatch) -> FrameBatch:
        """Draw frames with a teacher, without repetition, from the whole buffer."""
        if not self.full:
            raise ValueError("Fill the mixing buffer before drawing from it")
        slot, second = self.pairs.valid.nonzero(as_tuple=True)
        drawn = draw(seed, update, buffer=len(slot), batch=len(batch.uv))
        slot, second = slot[drawn], second[drawn]
        torch.index_select(self.pairs.features, 0, slot, out=batch.saved)
        for ring, level in zip(self.levels, batch.levels, strict=True):
            torch.index_select(ring, 0, slot * PAIR + second, out=level)
        batch.second.copy_(second)
        batch.uv.copy_(self.pairs.uv[slot, second])
        return batch


def frame_bytes(levels: Sequence[tuple[int, int, int]]) -> int:
    """Host memory of the CNN features of one frame."""
    return 2 * sum(int(np.prod(shape)) for shape in levels)
