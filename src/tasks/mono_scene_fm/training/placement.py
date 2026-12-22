"""Parent-owned train features and independent spawn workers for one allocation."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.multiprocessing as mp
from torch import Tensor

from ..configuration.experiments import experiments
from ..configuration.flow import FeatureSpec
from ..features.inputs import MODEL, Row, VideoInputs
from ..features.paths import feature_directory
from .data import Dataset, VerifiedDataset, verify_dataset


def resident_storage(data: VerifiedDataset, device: torch.device, free: int) -> Tensor:
    """Copy each train grid once, with no dtype conversion or giant host staging buffer."""
    sizes = data.train_sizes()
    required = sum(sizes) * torch.bfloat16.itemsize
    message = f"Train features require {required} bytes, {free} bytes free on {device}"
    if required > free:
        raise MemoryError(message)
    try:
        storage = torch.empty(sum(sizes), dtype=torch.bfloat16, device=device)
        for view, example in zip(storage.split(sizes), data.train, strict=True):
            file = example.files[0]
            view.view(file.shape).copy_(file.open())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    except torch.cuda.OutOfMemoryError as exc:
        raise MemoryError(message) from exc
    return storage


@dataclass(frozen=True)
class PreparedData:
    """Only the single backing tensor crosses spawn via IPC. No CPU grids in the pickle."""

    verified: VerifiedDataset
    storage: Tensor | None
    seconds: float
    free_before: int | None

    def open(self) -> Dataset:
        return self.verified.open(self.storage)

    def summary(self) -> Row:
        return dict(
            feature_placement="gpu" if self.storage is not None else "host",
            loaded_train_examples=len(self.verified.train),
            shared_train_bytes=0 if self.storage is None else self.storage.nbytes,
            free_before_bytes=self.free_before,
            prepare_seconds=self.seconds,
        )


def prepare_group(
    names: Sequence[str], teacher: str, placement: str, *, timing: bool
) -> tuple[VideoInputs, dict[str, PreparedData]]:
    """Verify one dataset per distinct feature specification, once across all trials."""
    if placement not in ("gpu", "host"):
        raise ValueError("Specify gpu or host for training features")
    configs = experiments()
    specs = {name: configs[name].features for name in names}
    device = None
    if placement == "gpu":
        if any(len(key) != 1 or key[0].backbone != MODEL for key in specs.values()):
            raise ValueError("GPU placement supports only the Qwen4 feature stream")
        from ..scripts.flow import gpu_device

        device = gpu_device()
    root = Path("/hpc_share") / os.environ["USER"] / "data"
    source = VideoInputs(root / "4891-match001-v1")
    cache: dict[tuple[FeatureSpec, ...], PreparedData] = {}
    for key in dict.fromkeys(specs.values()):
        start = time.monotonic()
        data = verify_dataset(
            source,
            tuple(feature_directory(f.version) for f in key),
            root / "mono_scene_fm" / teacher / "teacher",
            smoke=timing and placement == "host",
            specs=key,
        )
        free, storage = None, None
        if device is not None:
            free, _ = torch.cuda.mem_get_info(device)
            storage = resident_storage(data, device, free)
        cached = PreparedData(data, storage, time.monotonic() - start, free)
        print(
            json.dumps(dict(features=[s.version for s in key], **cached.summary())),
            flush=True,
        )
        cache[key] = cached
    return source, {name: cache[key] for name, key in specs.items()}


# Serialize IPC handle export from supervisor threads, not the workers' lifetimes.
_start_lock = threading.Lock()


def spawn_and_join(target: Callable[..., None], *args: Any) -> int:
    """An abnormal exit must not terminate siblings or poison a shared worker queue."""
    process = mp.get_context("spawn").Process(target=target, args=args)
    with _start_lock:
        process.start()
    process.join()
    code = process.exitcode
    process.close()
    if code is None:
        raise RuntimeError("Missing worker exit code")
    return int(code)
