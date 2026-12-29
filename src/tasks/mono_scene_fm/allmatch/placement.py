"""Train grids of all matches: on the GPU, in shared RAM, and the rest on the shared disk.

The 508 GB do not fit into the 256 GB of the job. Where a grid is follows from its size
alone: the largest ones go to the GPU, the next ones to RAM, and the smallest ones are
read just before their updates. It changes neither the order of the examples nor a single
value of them. Nothing is copied to another disk.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections import Counter
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import replace
from math import prod
from pathlib import Path

import torch
from torch import Tensor

from ..configuration.flow import FlowConfig
from ..features.inputs import Row, VideoInputs
from ..training.disk import (
    BUFFERS,
    MB_PER_S,
    DiskGrid,
    SharedDisk,
    each,
    inspect,
    load,
)
from ..training.ending import QUIET_SECONDS, guard
from ..training.pinned import (
    GB,
    JOB_BYTES,
    budget,
    mapped_bytes,
    private_bytes,
    require_left,
    share,
)
from ..training.placement import PreparedData
from .data import (
    NAME,
    AllMatch,
    AllMatchFeatures,
    Features,
    dataset,
    earlier_versions,
)
from .job import job_end, tell_stuck

WORKERS = 1  # the check before the run ends before the process of the run starts
# What the plan leaves free of the job's memory. More grids stay on disk for it.
HEADROOM = 6 * GB
PLANNED = JOB_BYTES - HEADROOM
ON_GPU = 48 * GB
# One run took 16.9 GB of the whole GPU at 1056 times (E033), and 1178 are the longest.
GPU_FOR_THE_RUN = 24 * GB
SHOWN = 25 * GB  # read between two lines of output
HELD_SECONDS = 600  # for taking 224 GB, which has taken less than a minute


def staging_bytes(largest: int, validation: int, buffers: int = BUFFERS) -> int:
    """The buffers for train grids of ``largest`` elements, and one for validation."""
    size: int = (buffers * largest + validation) * torch.bfloat16.itemsize
    return size


def split(
    sizes: Sequence[int],
    validation: int,
    gpu: int = ON_GPU,
    ram: int = PLANNED,
    buffers: int = BUFFERS,
) -> tuple[list[int], list[int], list[int]]:
    """Positions of the grids on the GPU, in RAM and on the shared disk.

    ``sizes`` are elements, ``gpu`` and ``ram`` bytes. Large grids on disk would need
    large buffers in RAM and on the GPU, so the smallest ones stay there.
    """
    order = sorted(range(len(sizes)), key=lambda i: (-sizes[i], i))
    count, used = 0, 0
    for index in order:
        used += sizes[index] * torch.bfloat16.itemsize
        if used > gpu:
            break
        count += 1
    on_gpu, rest = order[:count], order[count:]
    in_ram = sum(sizes[i] for i in rest)
    for stop in range(len(rest), -1, -1):
        largest = sizes[rest[stop]] if stop < len(rest) else 0
        staging = staging_bytes(largest, validation, buffers)
        needed = mapped_bytes(in_ram) + private_bytes(WORKERS, staging)
        if needed <= ram:
            return sorted(on_gpu), sorted(rest[:stop]), sorted(rest[stop:])
        if stop:
            in_ram -= sizes[rest[stop - 1]]
    raise MemoryError(f"The buffers alone need {needed} bytes of RAM, limit {ram}")


def require_gpu(size: int, device: torch.device, run: int = GPU_FOR_THE_RUN) -> None:
    """Before anything is read: room for ``size`` bytes of grids beside the run."""
    if device.type != "cuda":
        return
    alloc = os.environ.get("PYTORCH_ALLOC_CONF", "")
    if size and "expandable_segments:True" in alloc:
        raise ValueError("Grids on the GPU are shared without expandable_segments")
    free, _ = torch.cuda.mem_get_info(device)
    if size + run > free:
        raise MemoryError(
            f"{size} bytes of grids and {run} for the run do not fit on "
            f"{device}: {free} free"
        )


class Loading:
    """Reads grids into their places once, and says how fast.

    ``spare`` bytes of RAM must stay free all the time, for what comes after the grids.
    """

    def __init__(self, total: int, spare: int = 0):
        self.total, self.done, self.shown = total, 0, 0
        self.spare = spare
        self.start = time.monotonic()
        self._lock = threading.Lock()

    def __call__(self, grid: DiskGrid, out: Tensor) -> None:
        load(grid, out)
        with self._lock:
            self.done += grid.nbytes
            if self.done < self.total and self.done - self.shown < SHOWN:
                return
            self.shown = self.done
            seconds = time.monotonic() - self.start
            print(
                f"{time.strftime('%H:%M:%S')} grids: {self.done / 1e9:.0f} of "
                f"{self.total / 1e9:.0f} GB in {seconds:.0f} s, "
                f"{self.done / 1e6 / seconds:.0f} MB/s",
                flush=True,
            )
            require_left(self.spare)


def prepare_allmatch(
    cfg: FlowConfig,
    teacher: str,
    placement: str,
    resources: ExitStack | None,
    read_limit: float = MB_PER_S,
) -> tuple[VideoInputs, PreparedData]:
    """Check everything that is cheap to check first. The grids come last."""
    if teacher != NAME or cfg.allmatch_version is None:
        raise ValueError(f"The run on all matches reads the versions {NAME}")
    if placement != "pinned" or resources is None:
        raise ValueError("All matches train from pinned features")
    from ..scripts.flow import gpu_device

    device = gpu_device()
    start = time.monotonic()
    ends = job_end()
    disk = SharedDisk(read_limit)
    # For the check and the run too, until ``resources`` are closed.
    resources.enter_context(guard(disk.progress, tell_stuck(disk)))
    server = Path("/hpc_share") / os.environ["USER"] / "data"
    earlier = earlier_versions(server)
    data = AllMatch(server / "mono_scene_fm" / NAME)
    data.require_all()
    (spec,) = cfg.features
    prepared = place(
        data,
        AllMatchFeatures(data.source, earlier, spec),
        disk,
        device,
        resources,
        start=start,
        ends=ends,
    )
    print(json.dumps(prepared.summary()), flush=True)
    return earlier.match001, prepared


def place(
    data: AllMatch,
    features: Features,
    disk: SharedDisk,
    device: torch.device,
    resources: ExitStack,
    *,
    start: float,
    ends: float | None = None,
    gpu: int = ON_GPU,
    ram: int = PLANNED,
    job: int = JOB_BYTES,
    held: float = math.inf,
    gpu_for_the_run: int = GPU_FOR_THE_RUN,
    buffers: int = BUFFERS,
    beside: int = 0,
) -> PreparedData:
    """Every file is there and has its size before the first grid is read.

    ``job`` is the RAM that the job has reserved, of which ``ram`` is planned, and LSF
    keeps it for the job until ``held`` (``time.time``). The region has to be in place by
    then: all of its pages are taken at once, before the first grid. ``beside`` is for
    what this kind of run holds in addition to the grids, the buffers and ``HEADROOM``.

    The SHA-256 of a grid on the GPU or in RAM is checked here, in the one read of it.
    Those that stay on disk are checked by every read before its update.
    """
    rows, watched = data.training_rows()
    views = [data.view(row) for row in [*rows, *watched]]
    found = [features.find(v.row, v.table) for v in views]
    sizes = [prod(item.file.shape) for item in found]
    train, val = range(len(rows)), range(len(rows), len(views))

    largest_val = max(sizes[i] for i in val)
    on_gpu, in_ram, on_disk = split(
        [sizes[i] for i in train], largest_val, gpu, ram - beside, buffers
    )
    largest = max((sizes[i] for i in on_disk), default=0)
    elements = {
        name: sum(sizes[i] for i in part)
        for name, part in (("gpu", on_gpu), ("ram", in_ram), ("disk", on_disk))
    }
    bytes_on = {k: v * torch.bfloat16.itemsize for k, v in elements.items()}
    require_gpu(bytes_on["gpu"], device, gpu_for_the_run)
    # Before the region below takes its RAM.
    stats = data.statistics([views[i] for i in train])
    staging = staging_bytes(largest, largest_val, buffers)
    plan = budget([elements["ram"]], WORKERS, staging, job, beside)
    grids = each(lambda item: inspect(item.file, disk), found)

    checked = time.monotonic()
    loading = Loading(
        bytes_on["gpu"] + bytes_on["ram"], private_bytes(WORKERS, staging) + beside
    )
    # Before the region as well: these pass through buffers of their own.
    # Under expandable_segments no memory of the GPU can be shared, not even none of it.
    where = device if on_gpu else torch.device("cpu")
    storage = torch.empty(elements["gpu"], dtype=torch.bfloat16, device=where)
    each(
        loading,
        (grids[i] for i in on_gpu),
        storage.split([sizes[i] for i in on_gpu]) if on_gpu else (),
    )

    def fill(parts: list[Tensor]) -> None:
        each(loading, (grids[i] for i in in_ram), parts)

    if time.time() > held - HELD_SECONDS:
        raise MemoryError("Too late for the grids: LSF gives their RAM to others soon")
    region, registered = resources.enter_context(
        share([sizes[i] for i in in_ram], fill, device)
    )
    loaded = time.monotonic()
    there, resident = {*on_disk, *val}, {*on_gpu}
    examples = [
        view.example(item.file, grids[i] if i in there else None, on_device=i in resident)
        for i, (view, item) in enumerate(zip(views, found, strict=True))
    ]
    summary: Row = dict(
        examples=len(on_disk),
        bytes=bytes_on["disk"],
        by_version=dict(Counter(found[i].version for i in on_disk)),
        val_bytes=sum(grids[i].nbytes for i in val),
        buffers=buffers,
        buffer_bytes=largest * torch.bfloat16.itemsize,
        metadata_seconds=checked - start,
        load_seconds=loaded - checked,
        load_mb_per_s=loading.done / 1e6 / (loaded - checked),
        quiet_seconds=QUIET_SECONDS,
        **disk.totals(),
    )
    return PreparedData(
        replace(
            dataset(data, features, examples[: len(rows)], examples[len(rows) :]),
            stats=stats,
        ),
        storage,
        time.monotonic() - start,
        None,
        region=region,
        parent_register_seconds=registered,
        memory_plan=plan,
        disk=summary,
        staging_elements=largest,
        staging_buffers=buffers,
        ends=ends,
    )
