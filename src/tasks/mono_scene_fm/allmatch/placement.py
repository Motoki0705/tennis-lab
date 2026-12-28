"""Train grids of all matches: as many in shared RAM as the job may hold, the rest on disk.

The 508 GB do not fit into the 256 GB of the job. Which grids stay on the local disk of
the host follows from their sizes and the number of processes alone. It changes neither
the order of the examples nor a single value of them.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from math import prod
from pathlib import Path
from typing import Any, TypeVar

import torch

from ..configuration.flow import FlowConfig
from ..features.inputs import VideoInputs
from ..training.disk import (
    BUFFERS,
    READERS,
    DiskGrid,
    copy,
    load,
    missing_bytes,
    require_space,
    survey,
)
from ..training.features import GridFile
from ..training.pinned import (
    GB,
    JOB_BYTES,
    budget,
    mapped_bytes,
    private_bytes,
    share,
)
from ..training.placement import PreparedData
from .data import NAME, AllMatch, AllMatchFeatures, Located, dataset, earlier_versions

T = TypeVar("T")
# What the plan leaves free of the job's memory. More grids stay on disk for it.
HEADROOM = 6 * GB
PLANNED = JOB_BYTES - HEADROOM


def copies_directory() -> Path:
    """Copies of grids from NFS. They can be deleted whenever no job runs."""
    return Path("/var/tmp") / os.environ["USER"] / "mono_scene_fm_disk"


def staging_bytes(elements: int) -> int:
    size: int = torch.bfloat16.itemsize
    return BUFFERS * elements * size


def stay_on_disk(
    found: Sequence[Located], workers: int, limit: int = PLANNED
) -> list[int]:
    """Positions of the grids that do not go to RAM, as few as possible.

    Those of the older versions first: they are on the local disk already. Then the
    others, both in the order of the inputs.
    """
    sizes = [prod(item.file.shape) for item in found]
    order = sorted(range(len(found)), key=lambda i: (not found[i].local, i))
    in_ram, largest = sum(sizes), 0
    for count, index in enumerate([*order, None]):
        needed = mapped_bytes(in_ram) + private_bytes(workers, staging_bytes(largest))
        if needed <= limit:
            return sorted(order[:count])
        if index is not None:
            in_ram -= sizes[index]
            largest = max(largest, sizes[index])
    raise MemoryError(f"The buffers alone need {needed} bytes of RAM, limit {limit}")


def each(function: Callable[..., T], *columns: Iterable[Any]) -> list[T]:
    """In a few threads. The first failure keeps the remaining files unread."""
    with ThreadPoolExecutor(READERS, thread_name_prefix="fm-check") as pool:
        jobs = [pool.submit(function, *items) for items in zip(*columns, strict=True)]
        try:
            return [job.result() for job in jobs]
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def keep_on_disk(item: Located, copies: Path) -> DiskGrid:
    if item.local:
        return survey(item.file)
    return copy(item.file, copy_path(item, copies))


def copy_path(item: Located, copies: Path) -> Path:
    return copies / item.version / f"{item.file.path.parent.name}.safetensors"


def prepare_allmatch(
    configs: Mapping[str, FlowConfig],
    teacher: str,
    placement: str,
    *,
    parallel: int,
    resources: ExitStack | None,
) -> tuple[VideoInputs, dict[str, PreparedData]]:
    """Check everything that is cheap to check first. The grids come last."""
    first = next(iter(configs.values()))
    if teacher != NAME or any(c.allmatch_version is None for c in configs.values()):
        raise ValueError(f"Runs on all matches share a group and the versions {NAME}")
    if placement != "pinned" or resources is None:
        raise ValueError("All matches train from pinned features")
    if any(c.features != first.features for c in configs.values()):
        raise ValueError("One group shares the grids of one backbone")
    from ..scripts.flow import gpu_device

    device = gpu_device()
    start = time.monotonic()
    server = Path("/hpc_share") / os.environ["USER"] / "data"
    earlier = earlier_versions(server)
    data = AllMatch(server / "mono_scene_fm" / NAME)
    data.require_all()
    (spec,) = first.features
    prepared = place(
        data,
        AllMatchFeatures(data.source, earlier, spec),
        copies_directory(),
        device,
        parallel,
        resources,
        start=start,
    )
    print(json.dumps(prepared.summary()), flush=True)
    return earlier.match001, dict.fromkeys(configs, prepared)


def place(
    data: AllMatch,
    features: AllMatchFeatures,
    copies: Path,
    device: torch.device,
    parallel: int,
    resources: ExitStack,
    *,
    start: float,
    limit: int = PLANNED,
) -> PreparedData:
    rows, watched = data.training_rows()
    views = [data.view(row) for row in rows]
    val = [data.view(row) for row in watched]
    found = [features.find(v.row, v.table) for v in views]
    val_files = [features.find(v.row, v.table).file for v in val]

    chosen = stay_on_disk(found, parallel, limit)
    kept = sorted(set(range(len(found))) - set(chosen))
    sizes = [prod(item.file.shape) for item in found]
    largest = max((sizes[i] for i in chosen), default=0)
    plan = budget([sum(sizes[i] for i in kept)], parallel, staging_bytes(largest))
    copied = missing_bytes(
        (found[i].file, copy_path(found[i], copies))
        for i in chosen
        if not found[i].local
    )
    copies.mkdir(parents=True, exist_ok=True)
    require_space(copies, copied)

    val_grids = each(survey, val_files)
    on_disk = each(keep_on_disk, (found[i] for i in chosen), [copies] * len(chosen))
    checked = time.monotonic()
    in_ram: list[GridFile] = []

    def fill(parts: list[torch.Tensor]) -> None:
        in_ram.extend(each(load, (found[i].file for i in kept), parts))

    region, registered = resources.enter_context(
        share([sizes[i] for i in kept], fill, device)
    )
    examples = {
        **{
            i: views[i].example(grid.file, grid)
            for i, grid in zip(chosen, on_disk, strict=True)
        },
        **{i: views[i].example(file) for i, file in zip(kept, in_ram, strict=True)},
    }
    return PreparedData(
        dataset(
            data,
            features,
            [(view, examples[i]) for i, view in enumerate(views)],
            [(v, v.example(grid.file)) for v, grid in zip(val, val_grids, strict=True)],
        ),
        None,
        time.monotonic() - start,
        None,
        region=region,
        parent_register_seconds=registered,
        memory_plan=plan,
        disk=dict(
            examples=len(chosen),
            bytes=sum(grid.elements for grid in on_disk) * torch.bfloat16.itemsize,
            by_version=dict(Counter(found[i].version for i in chosen)),
            copied_bytes=copied,
            copies=str(copies),
            check_seconds=checked - start,
            buffers=BUFFERS,
            readers=READERS,
        ),
        staging_elements=largest,
    )
