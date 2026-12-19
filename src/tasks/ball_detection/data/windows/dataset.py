"""Read native all-frame windows and shared packs from frozen manifests."""

from __future__ import annotations

import json
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset, default_collate

from src.tasks.ball_detection.data.selection import TrainingInputs
from src.tasks.ball_detection.data.windows.all_frames import (
    AllFrameWindowConfig,
    child_starts,
    evaluation_windows,
)
from src.tasks.ball_detection.data.windows.plan import (
    ALL_FRAME_MANIFEST_SCHEMA,
    TemporalTargets,
    build_records,
    manifest_summaries,
)
from src.utils.data.verification import SharedFileVerification


def _window_uv(
    uv: NDArray[np.float32], native_size: tuple[int, int], *, endpoints: bool
) -> NDArray[np.float32]:
    """Project validated width-ratio targets onto the native pixel-centre grid."""
    if not np.isfinite(uv).all() or (uv < 0).any():
        raise ValueError("Ball coordinates must be finite and non-negative")
    if (uv > 1).any():
        # clip_targets divides by scale * (native_size - 1). The reader
        # validates both stored and native pixels before this normalization.
        size = np.asarray(native_size, np.float32)
        # A valid subpixel just inside the image can round to the upper
        # bound in float32. The strict half-open check belongs to the reader.
        if endpoints or (size <= 1).any() or (uv > size / (size - 1)).any():
            raise ValueError("Ball coordinates outside the native image")
        return np.minimum(uv, 1.0)
    return uv


class FrozenBallWindowDataset(Dataset[dict[str, Any]]):
    """Verify regenerated membership and read native RGB, timestamps and targets."""

    def __init__(self, manifest: Path, *, split: str, jpeg_decoder: str = "opencv") -> None:
        if jpeg_decoder not in {"opencv", "nvjpeg"}:
            raise ValueError("JPEG decoder must be explicit: opencv or nvjpeg")
        if split not in {"train", "val", "test"}:
            raise ValueError("Expected a declared train/val/test split")
        self.jpeg_decoder = jpeg_decoder
        self.manifest = json.loads(manifest.read_text())
        if self.manifest.get("schema") != ALL_FRAME_MANIFEST_SCHEMA:
            raise ValueError("Expected an all-frame manifest")
        if (manifest.parent / "PREPARATION_INCOMPLETE").exists():
            raise ValueError("All-frame preparation is incomplete")
        if set(self.manifest) != {"schema", "mode", "config", "input_kind", "inputs", "clips", "summaries"} or (
            self.manifest["mode"] not in {"train", "evaluation"} or self.manifest["input_kind"] != "mdd_only"
        ):
            raise ValueError("Invalid dataset window plan")
        self.inputs = TrainingInputs.reopen(self.manifest["inputs"])
        if self.manifest["config"].keys() != AllFrameWindowConfig.__dataclass_fields__.keys():
            raise ValueError("Incomplete window settings")
        config = AllFrameWindowConfig(**self.manifest["config"])
        self.window_length = config.window_length
        self.targets: dict[str, TemporalTargets] = {}
        self.records = build_records(self.inputs, config, split=split, targets=self.targets)
        expected = [r for r in self.manifest["clips"] if r["clip"]["split"] == split]
        if expected != [dict(clip=r["clip"], rgb_shard_sha256=r["rgb_shard_sha256"]) for r in self.records]:
            raise ValueError("Dataset clip or RGB shard identities differ")
        if self.manifest["mode"] == "evaluation":
            for record in self.records:
                record["windows"] = evaluation_windows(record["common_intervals"], self.window_length)
        actual = manifest_summaries(self.records, config, self.manifest["mode"])
        if self.manifest["summaries"][split] != actual[split]:
            raise ValueError("Dataset intervals, teachers, packs or evaluation owners changed")
        self.pack_windows: list[tuple[int, ...]] = []
        self.pack_sources: list[str] = []
        self.window_metadata: list[dict[str, Any]] = []
        self.windows: list[tuple[int, int]] = []
        for i, record in enumerate(self.records):
            if self.manifest["mode"] == "train":
                for pack in record["packs"]:
                    starts = child_starts(pack["start"], config)
                    first_index = len(self.windows)
                    for child_index, first in enumerate(starts):
                        self.windows.append((i, first))
                        self.window_metadata.append(dict(
                            interval_index=pack["interval_index"], pack_index=len(self.pack_windows),
                            pack_id=f"{record['clip']['clip_id']}:{pack['start']}:{config.pack_length}",
                            pack_start=pack["start"], child_index=child_index, children_per_pack=len(starts),
                        ))
                    self.pack_sources.append(self.inputs.clips[record["clip"]["clip_id"]].metadata.dataset)
                    self.pack_windows.append(tuple(range(first_index, len(self.windows))))
            else:
                for window in record["windows"]:
                    self.windows.append((i, window["start"]))
                    self.window_metadata.append(dict(window, pack_index=None, pack_id=None,
                                                     pack_start=None, child_index=None, children_per_pack=None))
        if not self.windows:
            raise ValueError(f"No accepted windows in {split}")

        self._image_verifier = SharedFileVerification({
            self.targets[r["clip"]["clip_id"]].images[0].path: r["rgb_shard_sha256"] for r in self.records
        })

    def __len__(self) -> int:
        return len(self.windows)

    def verify_image_files(self, workers: int, *, progress: Callable[[int, int], None] | None = None) -> None:
        self._image_verifier.verify_all(max(1, workers), progress=progress)

    def _read_images(self, data: TemporalTargets, start: int) -> dict[str, Any]:
        refs = data.images[start:start+self.window_length]
        # A camera-clip owns one shard. Both decoders share the upfront/lazy cache.
        self._image_verifier.verify(refs[0].path)
        width, height = refs[0].size
        shape = (len(refs), 3, height, width)
        if self.jpeg_decoder == "opencv":
            rgb = np.empty(shape, dtype=np.uint8)
            for i, ref in enumerate(refs):
                rgb[i] = ref.read_bgr()[..., ::-1].transpose(2, 0, 1)
            return dict(rgb=torch.from_numpy(rgb))
        packed = b"".join(ref.read_jpeg() for ref in refs)
        return dict(jpeg=torch.from_numpy(np.frombuffer(packed, dtype=np.uint8).copy()),
                    jpeg_lengths=tuple(ref.length for ref in refs), image_shape=shape)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record_index, start = self.windows[index]
        record = self.records[record_index]
        selected = self.inputs.clips[record["clip"]["clip_id"]]
        clip = selected.metadata
        data = self.targets[clip.clip_id]
        metadata = self.window_metadata[index]
        a, b = record["common_intervals"][metadata["interval_index"]]
        stop = start + self.window_length
        if not a <= start < stop <= b <= clip.frame_count:
            raise ValueError("Window leaves its declared common interval")
        indices: NDArray[np.int64] = np.arange(start, stop, dtype=np.int64)
        codes = data.codes[indices]
        position_valid = (codes == 1) | (codes == 4)
        heatmap_valid = codes != 0
        uv = _window_uv(data.uv[indices], clip.native_size, endpoints=selected.endpoints)
        images = self._read_images(data, start)
        pts = data.pts[indices]
        seconds = ((pts - pts[0]).astype(np.float64) * float(Fraction(clip.time_base))).astype(np.float32)
        if not np.isfinite(seconds).all() or (np.diff(seconds) <= 0).any():
            raise ValueError("Sampled timestamps must be finite and strictly increasing")
        sample = dict(**images, timestamps=torch.from_numpy(seconds), uv=torch.from_numpy(uv),
                      position_valid=torch.from_numpy(position_valid),
                      heatmap_valid=torch.from_numpy(heatmap_valid.copy()),
                      position_weight=torch.from_numpy(position_valid.astype(np.float32)),
                      heatmap_weight=torch.from_numpy(heatmap_valid.astype(np.float32)),
                      frame_indices=torch.from_numpy(indices),
                      frame_step=1, input_kind=self.manifest["input_kind"],
                      common_evaluation=False,
                      clip_id=clip.clip_id, start=start, source=selected.source,
                      source_size=torch.tensor(clip.native_size))
        distance = np.minimum(indices - a, b - 1 - indices)
        owner: NDArray[np.bool_] = np.zeros(self.window_length, dtype=np.bool_)
        if self.manifest["mode"] == "evaluation":
            left, right = metadata["owner_range"]
            owner = (indices >= left) & (indices < right)
        native_pts = data.pts
        edge_seconds = np.minimum(pts - native_pts[a], native_pts[b - 1] - pts).astype(np.float64) * float(Fraction(clip.time_base))
        sample.update(
            manifest_schema=ALL_FRAME_MANIFEST_SCHEMA, manifest_mode=self.manifest["mode"],
            label_kind=torch.from_numpy(codes.copy()), pts=torch.from_numpy(pts.copy()),
            native_fps=str(Fraction(clip.fps)), time_base=clip.time_base,
            interval_start=a, interval_stop=b, edge_distance=torch.from_numpy(distance),
            edge_bin=torch.from_numpy(np.searchsorted([1, 8, 16, 32, 64], distance, side="right")),
            edge_distance_seconds=torch.from_numpy(edge_seconds),
            owner_mask=torch.from_numpy(owner), score_mask=torch.from_numpy(owner & heatmap_valid),
            **{key: metadata[key] for key in ("pack_index", "pack_id", "pack_start", "child_index", "children_per_pack")},
        )
        return sample


def collate_window_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples or any(s.get("manifest_schema") != ALL_FRAME_MANIFEST_SCHEMA for s in samples):
        raise ValueError("Batch must contain all-frame windows")
    if any(s["input_kind"] != "mdd_only" or "pose" in s or "pose_valid" in s for s in samples):
        raise ValueError("MDD-only batches must not contain pose tensors")
    encoded = ["jpeg" in s for s in samples]
    if len(set(encoded)) != 1 or any(("rgb" in s) == encoded[i] for i, s in enumerate(samples)):
        raise ValueError("Batch must contain exactly one image representation")
    shapes = [s["image_shape"] if encoded[0] else tuple(s["rgb"].shape) for s in samples]
    if len(set(shapes)) != 1:
        raise ValueError("Batch images must share native shape; resize/padding is not automatic")
    shape = shapes[0]
    if len(shape) != 4 or shape[0] < 2 or shape[1] != 3:
        raise ValueError("Expected native T,3,H,W")
    length = shape[0]
    result: dict[str, Any] = {}
    if encoded[0]:
        for sample in samples:
            lengths = sample["jpeg_lengths"]
            if (sample["jpeg"].dtype != torch.uint8 or sample["jpeg"].ndim != 1
                    or len(lengths) != length or min(lengths) < 1 or sum(lengths) != sample["jpeg"].numel()
                    or sample["image_shape"][:2] != (length, 3)):
                raise ValueError("Invalid packed JPEG window")
        result.update(jpeg=torch.cat([s["jpeg"] for s in samples]),
                      jpeg_lengths=tuple(length for s in samples for length in s["jpeg_lengths"]),
                      image_shape=(len(samples), *shapes[0]))
    else:
        if any(s["rgb"].dtype != torch.uint8 or s["rgb"].ndim != 4 or s["rgb"].shape[:2] != (length, 3) for s in samples):
            raise ValueError("Coordinate samples require RGB uint8 T,3,H,W")
        result["rgb"] = default_collate([s["rgb"] for s in samples])
    for key in ("timestamps", "uv", "position_valid", "source_size", "frame_indices", "heatmap_valid", "position_weight", "heatmap_weight"):
        # PyTorch allocates the result directly in shared memory inside workers.
        # A plain stack would be copied again by multiprocessing's tensor sender.
        result[key] = default_collate([sample[key] for sample in samples])
    for key in ("clip_id", "start", "source", "frame_step", "common_evaluation", "input_kind"):
        result[key] = [sample[key] for sample in samples]
    if len({s["manifest_mode"] for s in samples}) != 1:
        raise ValueError("Cannot mix all-frame train and evaluation windows")
    for key in ("label_kind", "pts", "edge_distance", "edge_bin", "edge_distance_seconds", "owner_mask", "score_mask"):
        result[key] = default_collate([s[key] for s in samples])
    for key in ("manifest_schema", "manifest_mode", "native_fps", "time_base", "interval_start", "interval_stop",
                "pack_index", "pack_id", "pack_start", "child_index", "children_per_pack"):
        result[key] = [s[key] for s in samples]
    return result


class FrozenBallPackDataset(Dataset[list[dict[str, Any]]]):
    """Index shared packs, preserving all children, including zero-teacher ones."""

    def __init__(self, manifest: Path, *, split: str, jpeg_decoder: str = "opencv") -> None:
        self.window_dataset = FrozenBallWindowDataset(manifest, split=split, jpeg_decoder=jpeg_decoder)
        if self.window_dataset.manifest["mode"] != "train":
            raise ValueError("Pack datasets require an all-frame training manifest")

    def __len__(self) -> int:
        return len(self.window_dataset.pack_windows)

    def __getitem__(self, index: int) -> list[dict[str, Any]]:
        return [self.window_dataset[i] for i in self.window_dataset.pack_windows[index]]


def collate_pack_samples(packs: list[list[dict[str, Any]]]) -> dict[str, Any]:
    """Flatten complete packs and retain boundaries for each sampled occurrence."""
    if not packs or any(not p for p in packs):
        raise ValueError("Pack batches must contain nonempty complete packs")
    offsets = [0]
    for pack in packs:
        if (any(s.get("manifest_schema") != ALL_FRAME_MANIFEST_SCHEMA or s.get("manifest_mode") != "train" for s in pack)
                or len({s["pack_id"] for s in pack}) != 1
                or [s["child_index"] for s in pack] != list(range(len(pack)))
                or any(s["children_per_pack"] != len(pack) for s in pack)):
            raise ValueError("Each pack occurrence must contain every declared child in order")
        offsets.append(offsets[-1] + len(pack))
    result = collate_window_samples([s for pack in packs for s in pack])
    result["pack_offsets"] = tuple(offsets)
    return result
