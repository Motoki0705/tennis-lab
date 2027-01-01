"""From BF16 files to codes, through the RAM and the buffers, to the grid of an update."""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file
from torch import Tensor

from src.tasks.mono_scene_fm.allmatch.placement import split
from src.tasks.mono_scene_fm.compression import cache, packed
from src.tasks.mono_scene_fm.compression.cache import FILE, Cache, build, key_of
from src.tasks.mono_scene_fm.compression.packed import Packed
from src.tasks.mono_scene_fm.compression.restored import restored
from src.tasks.mono_scene_fm.compression.schemes import schemes
from src.tasks.mono_scene_fm.training import disk
from src.tasks.mono_scene_fm.training.data import Example, VerifiedExample
from src.tasks.mono_scene_fm.training.disk import (
    SharedDisk,
    Staging,
    inspect,
    load,
    read,
)
from src.tasks.mono_scene_fm.training.features import (
    FeatureFile,
    GridFile,
    file_identity,
)
from src.tasks.mono_scene_fm.training.prefetch import pinned_prefetch
from src.tennis_scene.analytics.ingest.input_files import file_sha256

CPU = torch.device("cpu")
LENGTHS = (17, 3, 5, 1, 4)  # 17 is more than a scheme takes at once
SOURCES = {"plain-v1": dict(manifest_sha256="a"), "flip-v1": dict(manifest_sha256="b")}
INPUTS = "0" * 64
FAST = 1e6  # MB/s


@pytest.fixture(autouse=True)
def small_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(disk, "CHUNK", 1000)


def bits(grid: Tensor) -> Tensor:
    return grid.contiguous().view(torch.int16)


@pytest.fixture
def grids(tmp_path: Path) -> tuple[list[FeatureFile], list[Tensor]]:
    """Two versions have a view of the same name, as it is and mirrored."""
    rng = torch.Generator().manual_seed(4)
    files, values = [], []
    for i, length in enumerate(LENGTHS):
        grid = (torch.randn(length, 2, 3, 64, generator=rng) * 9).to(torch.bfloat16)
        version, clip = ("plain-v1", i) if i < 3 else ("flip-v1", i - 3)
        path = tmp_path / version / f"clip_{clip:03d}-cam0" / "features.safetensors"
        path.parent.mkdir(parents=True)
        save_file({"features": grid}, path)
        files.append(FeatureFile(path, tuple(grid.shape), file_sha256(path)))
        values.append(grid)
    return files, values


def make(root: Path, scheme: str, files: Sequence[FeatureFile], **changes: Any) -> Any:
    options: dict[str, Any] = dict(disk=SharedDisk(FAST), workers=2) | changes
    return build(root, scheme, SOURCES, INPUTS, files, **options)


def example(file: FeatureFile, name: int, **options: Any) -> VerifiedExample:
    named = GridFile(file.path, file.shape, file_identity(file.path), file.packed)
    return VerifiedExample(
        dict(clip=str(name), camera="x"), {}, {}, (named,), **options
    )


def make_others(root: Path, files: Sequence[FeatureFile]) -> Any:
    """Codes of Q2, which no training can have."""
    found = schemes(torch.ones(768))["Q2"]
    with pytest.MonkeyPatch.context() as patch:
        for module in (cache, packed):
            patch.setattr(module, "kept", lambda name: found)
        return make(root, "Q2", files)


def test_an_update_gets_what_the_scheme_gives_back(
    grids: tuple[list[FeatureFile], list[Tensor]], tmp_path: Path
) -> None:
    """Of every place that a grid can be in, beside grids that are BF16 as before."""
    scheme = "Q1"
    files, values = grids
    before = [f.path.read_bytes() for f in files]
    report = make(tmp_path / "codes", scheme, files)
    assert [f.path.read_bytes() for f in files] == before
    # Of 2 bytes for a number are left 1 and the FP16 number of 32 of them.
    share_left = (1 + 2 / 32) / 2
    grid_bytes = sum(v.nbytes for v in values)
    data = report["bytes"] - sum(
        len(inspect(f, SharedDisk(FAST)).head)
        for f in map(Cache(tmp_path / "codes", scheme, SOURCES, INPUTS).find, files)
    )
    assert data == share_left * grid_bytes

    found = Cache(tmp_path / "codes", scheme, SOURCES, INPUTS)
    codes = [found.find(f) for f in files]
    reads = SharedDisk(FAST)
    # 0 and 3 in RAM, 1 and 4 on disk, each once as codes and 2 twice in BF16.
    resident = [codes[0], codes[3], files[2]]

    def fill(parts: list[Tensor]) -> None:
        for file, part in zip(resident, parts, strict=True):
            load(inspect(file, reads), part)

    region = torch.empty(sum(f.elements for f in resident), dtype=torch.bfloat16)
    views = region.split([f.elements for f in resident])
    fill(list(views))
    examples: list[Example] = [
        example(codes[0], 0).open(views[0]),
        example(codes[1], 1, disk=inspect(codes[1], reads)).open(),
        example(files[2], 2).open(views[2]),
        example(codes[3], 3).open(views[1]),
        example(codes[4], 4, disk=inspect(codes[4], reads)).open(),
        example(files[2], 5, disk=inspect(files[2], reads)).open(),
    ]
    assert all(
        e.features.is_meta == (i != 2)  # type: ignore[union-attr]
        for i, e in enumerate(examples)
    )
    largest = max(f.elements for f in (codes[1], codes[4], files[2]))
    staging = Staging(largest, reads, pin=False, buffers=2)
    order = [1, 0, 2, 5, 4, 3, 0, 1, 4]
    seen = []
    for sample, _, _, moved, info in pinned_prefetch(examples, order, CPU, staging):
        index = int(sample.row["clip"])
        seen.append(index)
        which = 2 if index == 5 else index
        plain = which == 2
        wanted = values[which] if plain else restored(scheme, values[which])
        assert isinstance(sample.features, Tensor)
        assert torch.equal(bits(sample.features), bits(wanted))
        assert moved == (1 if plain else share_left) * wanted.nbytes
        assert ("decode_seconds" in info) != plain
        assert ("disk_bytes" in info) == (index in (1, 4, 5))
    assert seen == order
    # A single use decodes too, and so do the codes of every view.
    for file, value in zip(codes, values, strict=True):
        assert torch.equal(
            bits(read(inspect(file, reads))), bits(restored(scheme, value))
        )


def test_codes_are_planned_by_the_room_that_they_take() -> None:
    """Twice as many fit beside the same buffers, for 8.5 bits and not 16."""
    shape = (1000, 28, 48, 768)
    codes = Packed("Q1", shape, INPUTS)
    assert 2 * codes.elements == 1000 * 28 * 48 * 24 * (32 + 2)
    bf16 = FeatureFile(Path("x"), shape, "")
    coded = FeatureFile(Path("x"), shape, "", codes)
    kept = [
        len(split([f.elements] * 300, bf16.elements, gpu=0)[1]) for f in (bf16, coded)
    ]
    # 250 GB less 12 for the processes, 3 buffers, and one of BF16.
    size = 1000 * 28 * 48 * 768 * 2
    left = 250e9 - 12e9 - size
    assert kept == [int(left / size) - 3, int(left / (size * 17 / 32)) - 3]


def test_it_goes_on_where_it_ended(
    grids: tuple[list[FeatureFile], list[Tensor]], tmp_path: Path
) -> None:
    files, _ = grids
    root = tmp_path / "codes"
    whole = make(tmp_path / "whole", "Q1", files)
    damaged = files[2].path.read_bytes()
    files[2].path.write_bytes(damaged[:-1] + bytes([damaged[-1] ^ 1]))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        make(root, "Q1", files, workers=1)
    with pytest.raises(FileNotFoundError):
        Cache(root, "Q1", SOURCES, INPUTS)
    # The longest ones come first: 17 is there, and 5 has failed. Of the others, one may
    # have begun before the end.
    left = [f for f in files if not (root / key_of(f)).exists()]
    assert files[0] not in left and files[2] in left and len(left) >= 3
    stamp = file_identity(root / key_of(files[0]) / FILE)
    files[2].path.write_bytes(damaged)
    report = make(root, "Q1", files)
    assert file_identity(root / key_of(files[0]) / FILE) == stamp
    assert (report["files"], report["written"]["files"]) == (5, len(left))
    assert report["written"]["source_bytes"] == 2 * sum(f.elements for f in left)
    assert report["bytes"] == whole["bytes"] > report["written"]["bytes"]
    for file in files:
        name = f"{key_of(file)}/{FILE}"
        assert (root / name).read_bytes() == (tmp_path / "whole" / name).read_bytes()
    # And once more, with nothing left to do.
    again = make(root, "Q1", files)
    assert again["written"]["files"] == 0
    assert again["manifest_sha256"] == report["manifest_sha256"]
    with pytest.raises(ValueError, match="Incompatible feature version"):
        make_others(root, files)


def rewrite(path: Path, change: Callable[[bytes], bytes]) -> None:
    path.write_bytes(change(path.read_bytes()))


def test_codes_that_are_not_right_stop(
    grids: tuple[list[FeatureFile], list[Tensor]], tmp_path: Path
) -> None:
    files, _ = grids
    root, other = tmp_path / "Q1", tmp_path / "Q2"
    make(root, "Q1", files)
    make_others(other, files)
    reads = SharedDisk(FAST)
    with pytest.raises(ValueError, match="not Q1 of these features"):
        Cache(other, "Q1", SOURCES, INPUTS)
    newer = SOURCES | {"flip-v1": dict(manifest_sha256="c")}
    with pytest.raises(ValueError, match="not Q1 of these features"):
        Cache(root, "Q1", newer, INPUTS)
    with pytest.raises(ValueError, match="not Q1 of these features"):
        Cache(root, "Q1", SOURCES, "1" * 64)
    for name in ("Q2", "Q3-32"):
        with pytest.raises(ValueError, match=f"{name} is not the scheme for a"):
            Cache(other, name, SOURCES, INPUTS)

    found = Cache(root, "Q1", SOURCES, INPUTS)
    changed = FeatureFile(files[0].path, files[0].shape, "1" * 64)
    with pytest.raises(ValueError, match="no codes of"):
        found.find(changed)
    path = found.find(files[0]).path
    good = path.read_bytes()
    # Both schemes have parts of the same size, so the header has to tell.
    shutil.copy(other / key_of(files[0]) / FILE, path)
    assert len(path.read_bytes()) == len(good)
    with pytest.raises(ValueError, match="expected .*Q1.*, not .*Q2"):
        inspect(found.find(files[0]), reads)
    path.write_bytes(good[:-1])
    with pytest.raises(ValueError, match="expected"):
        inspect(found.find(files[0]), reads)
    path.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    here = inspect(found.find(files[0]), reads)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load(here, torch.empty(here.elements, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run = example(here.file, 0, disk=here).open()
        next(pinned_prefetch([run], [0], CPU, Staging(here.elements, reads, pin=False)))
    # Nothing takes the BF16 file for codes, or the codes for the BF16 grid.
    bf16 = FeatureFile(files[0].path, files[0].shape, files[0].sha256, here.file.packed)
    with pytest.raises(ValueError, match="expected"):
        inspect(bf16, reads)
    with pytest.raises(ValueError, match="expected one BF16 grid"):
        inspect(FeatureFile(path, files[0].shape, here.file.sha256), reads)


def test_codes_without_room_on_the_disk_are_not_begun(
    grids: tuple[list[FeatureFile], list[Tensor]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    files, _ = grids
    usage = type("usage", (), dict(free=30 * 2 * 3 * 64 * 17 // 16 - 1))
    monkeypatch.setattr(cache.shutil, "disk_usage", lambda _: usage)  # type: ignore[attr-defined]
    with pytest.raises(OSError, match="to write"):
        make(tmp_path / "codes", "Q1", files)
    usage.free += 1  # type: ignore[attr-defined]
    make(tmp_path / "codes", "Q1", files)


def test_reads_and_writes_have_one_limit(tmp_path: Path) -> None:
    """20 kB there and 20 kB back at 400 kB/s are 0.1 s, less the first kB."""
    both = SharedDisk(0.4)
    data = memoryview(bytearray(range(200)) * 100)
    start = time.monotonic()
    both.write(tmp_path / "a", data)
    for offset in range(0, 20_000, 1000):
        both.fill(tmp_path / "a", memoryview(bytearray(1000)), offset)
    assert time.monotonic() - start > 0.0975 - 0.0025
    assert (tmp_path / "a").read_bytes() == data
    with pytest.raises(FileExistsError):
        both.write(tmp_path / "a", data)


def test_the_header_is_the_one_of_the_library(tmp_path: Path) -> None:
    """The places of the parts are computed. Here the file itself has them."""
    from safetensors import safe_open

    packed = Packed("Q1", (2, 2, 3, 64), INPUTS)
    parts = {
        name: torch.zeros(shape, dtype=dtype)
        for name, (dtype, shape, _) in packed._places().items()
    }
    path = tmp_path / "a.safetensors"
    save_file(parts, path, packed.metadata())
    length = int.from_bytes(path.read_bytes()[:8], "little")
    assert json.loads(path.read_bytes()[8 : 8 + length]) == packed.header()
    with safe_open(path, framework="pt") as file:
        told = json.loads(file.metadata()["grid"])
    assert (told["scheme"], told["shape"]) == ("Q1", [2, 2, 3, 64])
