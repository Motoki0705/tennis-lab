"""Codes on a real GPU: pinned RAM and buffers, the stream of the copies, the decoding."""

from contextlib import ExitStack

import pytest
import torch
from safetensors.torch import save_file

from src.tasks.mono_scene_fm.compression.cache import Cache, build
from src.tasks.mono_scene_fm.compression.restored import restored
from src.tasks.mono_scene_fm.training.data import VerifiedExample
from src.tasks.mono_scene_fm.training.disk import SharedDisk, Staging, inspect, load
from src.tasks.mono_scene_fm.training.features import (
    FeatureFile,
    GridFile,
    file_identity,
)
from src.tasks.mono_scene_fm.training.pinned import register, share
from src.tasks.mono_scene_fm.training.prefetch import pinned_prefetch
from src.tennis_scene.analytics.ingest.input_files import file_sha256

SOURCES = {"v1": dict(manifest_sha256="a")}


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("scheme", ["Q1", "Q2"])
def test_every_update_gets_the_bits_of_the_cpu(scheme, tmp_path):
    """While other work keeps the GPU busy, as an update does."""
    device = torch.device("cuda:0")
    torch.cuda.init()
    rng = torch.Generator().manual_seed(1)
    files, wanted = [], []
    for i, length in enumerate((40, 5, 17, 33)):
        grid = (torch.randn(length, 28, 48, 768, generator=rng) * 9).bfloat16()
        path = tmp_path / "v1" / f"clip_{i:03d}-cam0" / "features.safetensors"
        path.parent.mkdir(parents=True)
        save_file({"features": grid}, path)
        files.append(FeatureFile(path, tuple(grid.shape), file_sha256(path)))
        wanted.append(restored(scheme, grid))
    disk = SharedDisk(1e5)
    build(tmp_path / "codes", scheme, SOURCES, "0", files, disk, 2)
    cache = Cache(tmp_path / "codes", scheme, SOURCES, "0")
    codes = [cache.find(f) for f in files]

    def fill(parts):
        for file, part in zip(codes[:2], parts, strict=True):
            load(inspect(file, disk), part)

    def example(index, resident=None):
        file = codes[index]
        named = GridFile(file.path, file.shape, file_identity(file.path), file.packed)
        row = dict(clip=str(index), camera="x")
        on_disk = None if resident is not None else inspect(file, disk)
        return VerifiedExample(row, {}, {}, (named,), disk=on_disk).open(resident)

    with ExitStack() as resources:
        sizes = [f.elements for f in codes[:2]]
        region, _ = resources.enter_context(share(sizes, fill, device))
        storage = region.tensor()
        resources.enter_context(register(storage, device))
        examples = [example(i, part) for i, part in enumerate(storage.split(sizes))]
        examples += [example(2), example(3)]
        largest = max(f.elements for f in codes[2:])
        staging = Staging(largest, disk, pin=True, buffers=2)
        work = torch.randn(4096, 4096, device=device)
        order = [0, 2, 1, 3, 3, 0, 2, 1] * 3
        seen = []
        for sample, _, copied, size, info in pinned_prefetch(
            examples, order, device, staging
        ):
            index = int(sample.row["clip"])
            seen.append(index)
            for _ in range(20):
                work = torch.tanh(work @ work.T / 4096)
            same = sample.features.view(torch.int16) == wanted[index].to(device).view(
                torch.int16
            )
            assert bool(same.all())
            assert copied > 0 and info["decode_seconds"] > 0
            assert size == 2 * codes[index].elements
            print(
                f"{index}: {size / copied / 1e9:.1f} GB/s copied, "
                f"{sample.features.nbytes / info['decode_seconds'] / 1e9:.1f} decoded"
            )
        assert seen == order
