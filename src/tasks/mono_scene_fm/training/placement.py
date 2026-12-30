"""Parent-owned train features and independent spawn workers for one allocation."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
import torch.multiprocessing as mp
from torch import Tensor

from ..ball.store import VERSION
from ..configuration.experiments import experiments
from ..configuration.flow import FeatureSpec
from ..features.inputs import Row, VideoInputs
from ..features.paths import shared_feature_directory
from ..multiview.data import load_meiji, mix_meiji
from ..web.data import VerifiedWeb, load_web
from .data import Dataset, VerifiedDataset, verify_dataset
from .disk import BUFFERS, MB_PER_S, Staging
from .pinned import SharedRegion, budget, register, share_train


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
    """Share a packed tensor per modality. No CPU grids in the pickle."""

    verified: VerifiedDataset
    storage: Tensor | None
    seconds: float
    free_before: int | None
    pose_bytes: int = 0
    region: SharedRegion | None = None
    parent_register_seconds: float = 0.0
    memory_plan: dict[str, int] | None = None
    ball_bytes: int = 0
    web: VerifiedWeb | None = None
    web_region: SharedRegion | None = None
    meiji: VerifiedDataset | None = None
    meiji_region: SharedRegion | None = None
    # Some train grids stay on the shared disk: what they are, and the largest of them.
    # Beside a ``region``, ``storage`` holds others on the GPU.
    disk: Row | None = None
    staging_elements: int = 0
    staging_buffers: int = BUFFERS
    ends: float | None = None  # see ``Dataset``

    def open(self) -> Dataset:
        if self.region is not None:
            raise RuntimeError("Pinned data must stay registered for the entire worker")
        data = self.verified.open(self.storage)
        if self.meiji is not None:
            data = mix_meiji(data, self.meiji)
        return data if self.web is None else self.web.mix(data)

    @contextmanager
    def worker(self, device: torch.device) -> Iterator[tuple[Dataset, Row]]:
        info = self.summary()
        if self.region is None:
            yield self.open(), info
            return
        storage = self.region.tensor()
        with ExitStack() as stack:
            info["worker_register_seconds"] = stack.enter_context(
                register(storage, device)
            )
            data = replace(
                self.verified.open(storage, self.storage),
                resident=False,
                pinned=True,
                ends=self.ends,
            )
            grids = [e.disk for e in data.train if e.disk is not None]
            if grids:
                staging = Staging(
                    self.staging_elements,
                    grids[0].disk,
                    pin=device.type == "cuda",
                    buffers=self.staging_buffers,
                )
                data = replace(data, staging=staging)
            if self.meiji is not None:
                assert self.meiji_region is not None
                grids = self.meiji_region.tensor()
                info["worker_meiji_register_seconds"] = stack.enter_context(
                    register(grids, device)
                )
                data = mix_meiji(data, self.meiji, grids)
            if self.web is not None:
                assert self.web_region is not None
                grids = self.web_region.tensor()
                info["worker_web_register_seconds"] = stack.enter_context(
                    register(grids, device)
                )
                data = self.web.mix(data, grids)
            yield data, info

    def summary(self) -> Row:
        info = self._match_summary()
        for name, data, region in (
            ("web", self.web, self.web_region),
            ("meiji", self.meiji, self.meiji_region),
        ):
            if data is not None:
                info[name] = dict(
                    loaded_train_examples=len(data.train),
                    shared_train_bytes=0
                    if region is None
                    else region.elements * torch.bfloat16.itemsize,
                )
        return info

    def _match_summary(self) -> Row:
        if self.region is not None or self.memory_plan is not None:
            return dict(
                feature_placement="pinned",
                loaded_train_examples=len(self.verified.train),
                shared_train_bytes=0
                if self.region is None
                else self.region.elements * torch.bfloat16.itemsize,
                prepare_seconds=self.seconds,
                parent_register_seconds=self.parent_register_seconds,
                memory_plan=self.memory_plan,
                **(
                    {"gpu_train_bytes": self.storage.nbytes}
                    if self.storage is not None
                    else {}
                ),
                **({"disk": self.disk} if self.disk is not None else {}),
            )
        return dict(
            feature_placement="gpu"
            if self.storage is not None or self.pose_bytes
            else "host",
            loaded_train_examples=len(self.verified.train),
            shared_train_bytes=0 if self.storage is None else self.storage.nbytes,
            shared_pose_bytes=self.pose_bytes,
            **({"shared_ball_bytes": self.ball_bytes} if self.ball_bytes else {}),
            free_before_bytes=self.free_before,
            prepare_seconds=self.seconds,
        )


def prepare_group(
    names: Sequence[str],
    teacher: str,
    placement: str,
    *,
    timing: bool,
    parallel: int = 1,
    resources: ExitStack | None = None,
    read_limit: float = MB_PER_S,
) -> tuple[VideoInputs, dict[str, PreparedData]]:
    """Verify one dataset per distinct feature specification, once across all trials.

    ``read_limit`` holds back the run on all matches, which reads all the time.
    """
    if placement not in ("gpu", "host", "pinned"):
        raise ValueError("Specify gpu, pinned or host for training features")
    configs = experiments()
    if any(configs[name].allmatch_version for name in names):
        from ..allmatch.placement import prepare_allmatch

        if len(names) != 1 or parallel != 1 or timing:
            raise ValueError("The run on all matches has its job for itself")
        source, prepared = prepare_allmatch(
            configs[names[0]], teacher, placement, resources, read_limit
        )
        return source, {names[0]: prepared}
    # One group reads one teacher directory, so the caches below need no version.
    (teacher_version, *others) = {configs[name].teacher_version for name in names}
    if others or teacher_version not in (None, teacher):
        raise ValueError("One group trains on the teacher that its runs name")
    specs = {
        name: (
            configs[name].features,
            configs[name].skeleton,
            (configs[name].ball_version or VERSION) if configs[name].ball_2d else None,
        )
        for name in names
    }
    mixed = [name for name in dict.fromkeys(names) if configs[name].web_version]
    joint = [name for name in dict.fromkeys(names) if configs[name].meiji_version]
    if (mixed or joint) and placement == "gpu":
        raise ValueError("Mixtures train from pinned or host features only")
    if timing and (mixed or joint and placement != "pinned"):
        raise ValueError("Timing covers pinned three-camera mixtures, not Web ones")
    if len({configs[name].features for name in joint}) > 1:
        raise ValueError("One group shares the three-camera grids of one backbone")
    device = None
    if placement == "pinned" and (
        resources is None or any(len(key) > 1 for key, _, _ in specs.values())
    ):
        raise ValueError(
            "Pinned placement supports at most one managed visual stream per run"
        )
    if (
        placement == "pinned"
        and timing
        and any(not key for key, _, _ in specs.values())
    ):
        raise ValueError("Pinned transfer timing requires a visual stream")
    if placement in ("gpu", "pinned"):
        from ..scripts.flow import gpu_device

        device = gpu_device()
    root = Path("/hpc_share") / os.environ["USER"] / "data"
    source = VideoInputs(root / "4891-match001-v1")
    cache: dict[tuple[tuple[FeatureSpec, ...], bool, str | None], PreparedData] = {}
    grids: dict[tuple[FeatureSpec, ...], Tensor] = {}
    poses = None
    balls: dict[str, Tensor] = {}
    checked: dict[tuple[tuple[FeatureSpec, ...], bool], VerifiedDataset] = {}
    for key, skeleton, version in dict.fromkeys(specs.values()):
        start = time.monotonic()
        ball_version = None if version == VERSION else version
        if version and (key, skeleton) in checked:
            data = checked[key, skeleton].with_ball(source, ball_version)
        else:
            data = verify_dataset(
                source,
                tuple(shared_feature_directory(f.version) for f in key),
                root / "mono_scene_fm" / teacher / "teacher",
                smoke=timing and placement == "host",
                specs=key,
                skeleton=skeleton,
                ball_2d=version is not None,
                ball_version=ball_version,
                teacher_version=teacher_version,
            )
            if version:
                checked[key, skeleton] = data
        free_before, storage = None, None
        if placement == "gpu" and device is not None:
            free_before, _ = torch.cuda.mem_get_info(device)
            free = free_before
            if skeleton:
                assert data.poses is not None
                if poses is None:
                    if data.poses.nbytes > free:
                        raise MemoryError("Insufficient memory for skeletons")
                    poses = data.poses.to(device)
                    free -= poses.nbytes
                data = replace(data, poses=poses)
            if version:
                assert data.balls is not None
                if version not in balls:
                    if data.balls.nbytes > free:
                        raise MemoryError("Insufficient memory for ball detections")
                    balls[version] = data.balls.to(device)
                    free -= balls[version].nbytes
                data = replace(data, balls=balls[version])
            if key:
                if key not in grids:
                    grids[key] = resident_storage(data, device, free)
                storage = grids[key]
        cached = PreparedData(
            data,
            storage,
            time.monotonic() - start,
            free_before,
            poses.nbytes if skeleton and poses is not None else 0,
            ball_bytes=balls[version].nbytes if version and version in balls else 0,
        )
        cache[key, skeleton, version] = cached
    web = load_web(configs[mixed[0]], "train") if mixed else None
    web_region = None
    # The grids are verified and shared once. Each detector brings its own ball points.
    meiji: dict[str, VerifiedDataset] = {}
    for name in joint:
        meiji[name] = load_meiji(configs[name], next(iter(meiji.values()), None))
    meiji_region = None
    if placement == "pinned":
        assert resources is not None and device is not None
        unique = {key: item.verified for (key, _, _), item in cache.items() if key}
        sizes = [sum(d.train_sizes()) for d in unique.values()]
        if web is not None:
            sizes.append(sum(web.train_sizes()))
        if joint:
            sizes.append(sum(meiji[joint[0]].train_sizes()))
        plan = budget(sizes, parallel)
        if web is not None:
            web_region, _ = resources.enter_context(share_train(web, device))
        if joint:
            meiji_region, _ = resources.enter_context(
                share_train(meiji[joint[0]], device)
            )
        # Skeleton-only runs share the allocation budget but have no grids to pin.
        for pair, item in cache.items():
            if not pair[0]:
                cache[pair] = replace(item, memory_plan=plan)
        for key, data in unique.items():
            start = time.monotonic()
            region, elapsed = resources.enter_context(share_train(data, device))
            seconds = time.monotonic() - start
            for pair, item in cache.items():
                if pair[0] == key:
                    cache[pair] = replace(
                        item,
                        region=region,
                        seconds=item.seconds + seconds,
                        parent_register_seconds=elapsed,
                        memory_plan=plan,
                    )
    for (key, _, _), item in cache.items():
        print(
            json.dumps(dict(features=[s.version for s in key], **item.summary())),
            flush=True,
        )
    result = {name: cache[key] for name, key in specs.items()}
    for name in mixed:
        result[name] = replace(result[name], web=web, web_region=web_region)
    for name in joint:
        result[name] = replace(
            result[name], meiji=meiji[name], meiji_region=meiji_region
        )
    for name in dict.fromkeys(mixed + joint):
        summary = result[name].summary()
        shared = {k: summary[k] for k in ("web", "meiji") if k in summary}
        print(json.dumps({name: shared}), flush=True)
    return source, result


# Serialize IPC handle export from supervisor threads, not the workers' lifetimes.
_start_lock = threading.Lock()
KILLED_SECONDS = 60.0  # for a killed process to be gone


def spawn_and_join(
    target: Callable[..., None], *args: Any, limit: float | None = None
) -> int:
    """An abnormal exit must not terminate siblings or poison a shared worker queue.

    A process that is still running after ``limit`` seconds is killed: TimeoutError. If
    it is not gone then, this process has to leave by ``ending.end_failed``.
    """
    process = mp.get_context("spawn").Process(target=target, args=args)
    with _start_lock:
        process.start()
    process.join(limit)
    if process.is_alive():
        # Not SIGTERM: a process that hangs in the driver may never handle it.
        process.kill()
        process.join(KILLED_SECONDS)
        gone = not process.is_alive()  # Not while the kernel waits for a disk or GPU.
        raise TimeoutError(f"no end within {limit:g} s, killed ({gone=})")
    code = process.exitcode
    process.close()
    if code is None:
        raise RuntimeError("Missing worker exit code")
    return int(code)
