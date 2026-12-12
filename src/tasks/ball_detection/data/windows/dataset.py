"""Read native all-frame windows and shared packs from frozen manifests."""

from __future__ import annotations

import json
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset, default_collate

from src.tasks.ball_detection.data.annotation_states import (
    AnnotationStates,
    annotation_states,
)
from src.tasks.ball_detection.data.clip_identity import clip_semantic_digest
from src.tasks.ball_detection.data.store import BallFrameStore, ClipRecord
from src.tasks.ball_detection.data.windows.all_frame_manifest import (
    ALL_FRAME_MANIFEST_SCHEMA,
    validate_all_frame_manifest,
)
from src.tasks.ball_detection.data.windows.all_frames import (
    child_starts,
    decode_label_runs,
)
from src.utils.checksum import dual_sha256
from src.utils.data.file_ranges import FileRangeReader
from src.utils.data.verification import (
    FileVersion,
    SharedFileVerification,
    file_version,
)


class FrozenBallWindowDataset(Dataset[dict[str, Any]]):
    """Read and verify native RGB, timestamps and frozen teacher masks."""

    def __init__(self, manifest: Path, *, split: str, jpeg_decoder: str = "opencv") -> None:
        if jpeg_decoder not in {"opencv", "nvjpeg"}:
            raise ValueError("JPEG decoder must be explicit: opencv or nvjpeg")
        if split not in {"train", "val", "test"}:
            raise ValueError("Expected a declared train/val/test split")
        self.jpeg_decoder = jpeg_decoder
        self._jpeg_reader = FileRangeReader()
        self.manifest = json.loads(manifest.read_text())
        if self.manifest.get("schema") != ALL_FRAME_MANIFEST_SCHEMA:
            raise ValueError("Expected an all-frame manifest")
        if (manifest.parent / "PREPARATION_INCOMPLETE").exists():
            raise ValueError("All-frame preparation is incomplete")
        root = Path(self.manifest["ball_store"]["directory"])
        for name, expected_digest in self.manifest["ball_store"]["hashes"].items():
            if dual_sha256(root / name) != expected_digest:
                raise ValueError("Ball snapshot changed")
        self.store = BallFrameStore(root)
        config = validate_all_frame_manifest(self.manifest, self.store)
        self.window_length = config.window_length
        self.records = [r for r in self.manifest["clips"] if r["clip"]["split"] == split]
        self.pack_windows: list[tuple[int, ...]] = []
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
                    self.pack_windows.append(tuple(range(first_index, len(self.windows))))
            else:
                for window in record["windows"]:
                    self.windows.append((i, window["start"]))
                    self.window_metadata.append(dict(window, pack_index=None, pack_id=None,
                                                     pack_start=None, child_index=None, children_per_pack=None))
        if not self.windows:
            raise ValueError(f"No accepted windows in {split}")
        self._shared_rgb_verification = SharedFileVerification({
            self.store.image_path(self.store.clip_by_id(record["clip"]["clip_id"])): record["rgb_shard_sha256"]
            for record in self.records
        })
        for record in self.records:
            video = self.store.video_frames.get(record["clip"]["clip_id"])
            if video and video.media_sha256 != record["rgb_shard_sha256"]:
                raise ValueError("Frozen video hash differs from its publication contract")
        self._rgb_versions: dict[str, FileVersion] = {}
        self._states: dict[str, AnnotationStates] = {}
        self._label_kinds: dict[str, NDArray[np.uint8]] = {}

    def __len__(self) -> int:
        return len(self.windows)

    def verify_image_files(self, workers: int, *, progress: Callable[[int, int], None] | None = None) -> None:
        self._shared_rgb_verification.verify_all(max(1, workers), progress=progress)

    def _verify_clip(self, record: dict[str, Any], clip: ClipRecord) -> AnnotationStates:
        path = self.store.image_path(clip)
        version = file_version(path)
        if clip.clip_id not in self._rgb_versions:
            version = self._shared_rgb_verification.verify(path)
            if "semantic_sha256" in record and clip_semantic_digest(self.store, clip) != record["semantic_sha256"]:
                raise ValueError("Frozen clip GT/geometry identity mismatch")
            states = annotation_states(self.store, clip)
            self._label_kinds[clip.clip_id] = decode_label_runs(record["label_runs"], clip.frame_count)
            self._rgb_versions[clip.clip_id] = version
            self._states[clip.clip_id] = states
        elif self._rgb_versions[clip.clip_id] != version:
            raise ValueError("RGB shard changed during dataset use")
        return self._states[clip.clip_id]

    def _read_images(self, clip: ClipRecord, indices: NDArray[np.int64]) -> dict[str, Any]:
        images: dict[str, Any] = {}
        payloads = self.store.read_video_window(clip, indices.tolist(), version=self._rgb_versions[clip.clip_id]) \
            if clip.clip_id in self.store.video_frames else None
        if self.jpeg_decoder == "opencv":
            rgb: NDArray[np.uint8] = np.empty((self.window_length, 3, clip.height, clip.width), np.uint8)
            for position, frame in enumerate(indices):
                image = self.store.read_bgr(self.store.row_of(clip, int(frame))) if payloads is None else cv2.imdecode(
                    np.frombuffer(payloads[position], dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None or image.shape != (clip.height, clip.width, 3):
                    raise ValueError("JPEG failed to decode to its native dimensions")
                rgb[position] = image[..., ::-1].transpose(2, 0, 1)
            images["rgb"] = torch.from_numpy(rgb)
        else:
            rows = self.store.clip_start[clip.index] + indices
            ranges = [(int(self.store.frames["offset"][row]), int(self.store.frames["length"][row])) for row in rows]
            path = self.store.image_path(clip)
            packed = self._jpeg_reader.read(path, ranges, self._rgb_versions[clip.clip_id]) if payloads is None else \
                np.frombuffer(b"".join(payloads), dtype=np.uint8).copy()
            images.update(jpeg=torch.from_numpy(packed),
                          jpeg_lengths=tuple(length for _, length in ranges),
                          image_shape=(self.window_length, 3, clip.height, clip.width))
        return images

    def __getitem__(self, index: int) -> dict[str, Any]:
        record_index, start = self.windows[index]
        record = self.records[record_index]
        clip = self.store.clip_by_id(record["clip"]["clip_id"])
        metadata = self.window_metadata[index]
        a, b = record["common_intervals"][metadata["interval_index"]]
        stop = start + self.window_length
        if not a <= start < stop <= b <= clip.frame_count:
            raise ValueError("Window leaves its declared common interval")
        indices: NDArray[np.int64] = np.arange(start, stop, dtype=np.int64)
        states = self._verify_clip(record, clip)
        codes = self._label_kinds[clip.clip_id][indices]
        position_valid = codes == 1
        heatmap_valid = codes != 0
        images = self._read_images(clip, indices)
        uv: NDArray[np.float32] = np.zeros((self.window_length, 2), np.float32)
        denominator = clip.scale * np.asarray((clip.source_width - 1, clip.source_height - 1), np.float32)
        uv[position_valid] = states.xy[indices[position_valid]] / denominator
        if not np.isfinite(uv).all() or ((uv[position_valid] < 0) | (uv[position_valid] > 1)).any():
            raise ValueError("Observed coordinates exceed the source endpoint grid")
        rows = self.store.clip_rows(clip)
        pts = self.store.frames["pts"][rows[indices]]
        seconds = ((pts - pts[0]).astype(np.float64) * float(Fraction(clip.time_base))).astype(np.float32)
        if not np.isfinite(seconds).all() or (np.diff(seconds) <= 0).any():
            raise ValueError("Sampled timestamps must be finite and strictly increasing")
        sample = dict(**images, timestamps=torch.from_numpy(seconds), uv=torch.from_numpy(uv),
                      position_valid=torch.from_numpy(position_valid),
                      heatmap_valid=torch.from_numpy(heatmap_valid.copy()),
                      frame_indices=torch.from_numpy(indices),
                      frame_step=1, input_kind=self.manifest["input_kind"],
                      common_evaluation=False,
                      clip_id=clip.clip_id, start=start, source=clip.source,
                      source_size=torch.tensor((clip.source_width, clip.source_height)))
        distance = np.minimum(indices - a, b - 1 - indices)
        owner: NDArray[np.bool_] = np.zeros(self.window_length, dtype=np.bool_)
        if self.manifest["mode"] == "evaluation":
            left, right = metadata["owner_range"]
            owner = (indices >= left) & (indices < right)
        native_pts = self.store.frames["pts"][rows]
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
    for key in ("timestamps", "uv", "position_valid", "source_size", "frame_indices", "heatmap_valid"):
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
