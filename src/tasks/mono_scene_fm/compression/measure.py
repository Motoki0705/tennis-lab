"""The small comparison of E037, one view after the other and on the CPU only.

Every scheme writes a file, reads it again and decodes it. The errors are those of what
comes out, by the regions of ``regions.py``.

python -m src.tasks.mono_scene_fm.compression.measure VIEW... --root INPUTS --events TABLE \
    --encoded DIRECTORY --stored VERSIONS --output DIRECTORY [--lossless]

A view is ``match_001-clip_036-cam2``, and with ``/flipped`` its mirrored one. ``encoded``
has the grids that ``selfcorrect.gradients`` has made, and ``stored`` copies of the files of
the server. The first run also measures the steps of Qc, on the views of other clips.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from numpy.typing import NDArray
from safetensors.torch import load_file, save_file
from torch import Tensor

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json

from ..allmatch.data import AllMatch
from ..allmatch.inputs import AllMatchInputs
from ..evaluation.body import Body
from ..features.inputs import Row
from ..selfcorrect.config import CONDITIONS, load
from ..selfcorrect.contacts import EventTable
from ..selfcorrect.data import mirrored
from ..training.data import Example
from . import store
from .lossless import orders
from .regions import Mask, regions
from .schemes import AT_ONCE, Best, PerChannel, Scheme, schemes

# By E037: of each match the shortest, the middle and the longest of the 60 local views.
LOCAL = (
    "match_001-clip_060-cam0",
    "match_001-clip_036-cam2",
    "match_001-clip_008-cam3",
    "match_002-clip_017-cam3",
    "match_002-clip_011-cam2",
    "match_002-clip_016-cam3",
    "match_003-clip_041-cam3",
    "match_003-clip_029-cam2",
    "match_003-clip_013-cam3",
    "video_000-clip_010-cam0",
    "video_000-clip_004-cam0",
    "video_000-clip_008-cam1",
    "video_001-clip_011-cam0",
    "video_001-clip_004-cam1",
    "video_001-clip_012-cam1",
    "match_007-clip_023-cam0",
    "match_007-clip_001-cam0",
    "match_007-clip_005-cam1",
)
STORED = (
    "match_001-clip_036-cam2/flipped",
    "match_003-clip_029-cam2/flipped",
    "video_000-clip_004-cam0/flipped",
    "match_007-clip_001-cam0/flipped",
    "match_001-clip_035-cam3",
)
MARGIN = 1.1  # of the steps of Qc, above the largest number that was seen


def read(path: Path) -> Tensor:
    if path.suffix == ".safetensors":
        return load_file(path)["features"]
    grid = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(grid, Tensor):
        raise ValueError(f"{path}: expected one tensor")
    return grid


def steps_of(encoded: Path, output: Path) -> Tensor:
    """For Qc, of all local views whose clips are not compared."""
    path = output / "steps.safetensors"
    if not path.exists():
        clips = {name.rsplit("-", 1)[0] for name in LOCAL}
        files = sorted(
            p for p in encoded.glob("*.pt") if p.stem.rsplit("-", 1)[0] not in clips
        )
        if len(files) != 38:
            raise ValueError(f"Expected 38 views to calibrate with, found {len(files)}")
        largest = torch.stack([read(p).abs().amax((0, 1, 2)) for p in files])
        steps = largest.float().amax(0) * MARGIN / PerChannel.top
        save_file(
            dict(steps=steps), path, {"views": json.dumps([p.stem for p in files])}
        )
    return load_file(path)["steps"]


def compared(found: Tensor, grid: Tensor) -> dict[str, NDArray[np.float32]]:
    """For every token [T,28,48]."""
    rows = []
    for a, b in zip(found.split(AT_ONCE), grid.split(AT_ONCE), strict=True):
        a, b = a.float(), b.float()
        size = b.norm(dim=-1)
        rows.append(
            torch.stack(
                (
                    (a - b).norm(dim=-1) / size,
                    (a - b).square().mean(-1),
                    (a * b).sum(-1) / (a.norm(dim=-1) * size),
                )
            )
        )
    values = torch.cat(rows, 1).numpy()
    return dict(zip(("relative", "mse", "cosine"), values, strict=True))


def by_region(values: dict[str, NDArray[np.float32]], where: dict[str, Mask]) -> Row:
    found: Row = {}
    for region, mask in where.items():
        if not mask.any():
            continue
        row: Row = dict(tokens=int(mask.sum()))
        for name, value in values.items():
            # The bad end of a cosine is the low one.
            bad, worst = (5, 0) if name == "cosine" else (95, 100)
            inside = value[mask].astype(np.float64)
            row[name] = [float(np.percentile(inside, p)) for p in (50, bad, worst)]
        found[region] = row
    return found


def rounding(grid: Tensor) -> NDArray[np.float32]:
    """The relative error of a token that BF16 itself is expected to make: an even error
    within a step is the step over the root of 12."""
    rows = []
    for part in grid.split(AT_ONCE):
        x = part.float()
        step = torch.ldexp(torch.ones_like(x), torch.frexp(x).exponent - 8)
        step = torch.where(x == 0, 0, step)
        rows.append(step.norm(dim=-1) / 12**0.5 / x.norm(dim=-1))
    return torch.cat(rows).numpy()


def of_channels(grid: Tensor) -> Row:
    """What makes one step for many channels a good or a bad choice."""
    size = grid.shape[:3].numel()
    total, square = (torch.zeros(grid.shape[-1], dtype=torch.float64) for _ in range(2))
    top = torch.zeros(grid.shape[-1], dtype=torch.int64)
    for part in grid.split(AT_ONCE):
        x = part.float()
        total += x.sum((0, 1, 2), dtype=torch.float64)
        square += x.square().sum((0, 1, 2), dtype=torch.float64)
        top += torch.bincount(x.abs().argmax(-1).flatten(), minlength=len(top))
    return dict(
        mean=(total / size).tolist(),
        rms=(square / size).sqrt().tolist(),
        largest=grid.abs().amax((0, 1, 2)).float().tolist(),
        largest_of_token=(top / size).tolist(),  # the share of the tokens
    )


def through_a_file(
    name: str, scheme: Scheme, grid: Tensor, source: str, work: Path
) -> tuple[Tensor, Row, dict[str, Tensor]]:
    head = store.header(name, scheme, grid.shape, source)
    begin = time.monotonic()
    parts = scheme.encode(grid)
    encoded = time.monotonic() - begin
    path = work / f"{name}.safetensors"
    digest = store.save(path, head, parts)
    size = path.stat().st_size
    parts = store.load(path, head, digest)
    path.unlink()
    begin = time.monotonic()
    found = store.decoded(scheme, parts, head)
    row: Row = dict(
        bytes=size,
        share=size / grid.nbytes,
        encode_seconds=encoded,
        decode_seconds=time.monotonic() - begin,
    )
    return found, row, parts


def measure(
    grid: Tensor,
    source: str,
    where: dict[str, Mask],
    kinds: dict[str, Scheme],
    work: Path,
) -> Row:
    found: Row = {}
    for name, scheme in kinds.items():
        decoded, row, parts = through_a_file(name, scheme, grid, source, work)
        if name.startswith("QL"):
            if not torch.equal(decoded.view(torch.int16), grid.view(torch.int16)):
                raise ValueError(f"{name}: not the same bits")
        else:
            row["regions"] = by_region(compared(decoded, grid), where)
        if "beyond" in parts:
            row["beyond"] = int(parts["beyond"])
        if isinstance(scheme, Best):  # the share of each coder in the 24 groups
            chosen = scheme.chosen(parts).flatten(0, 2)
            row["chosen"] = [
                (chosen == i).double().mean(0).tolist()
                for i in range(len(scheme.coders))
            ]
        found[name] = row
        print(name, f"{row['share']:.4f}", flush=True)
    return found


def main(arguments: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("views", nargs="+")
    for name in ("root", "events", "encoded", "stored", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path("/dev/shm"))
    parser.add_argument("--lossless", action="store_true")
    args = parser.parse_args(arguments)
    args.output.mkdir(parents=True, exist_ok=True)
    steps = steps_of(args.encoded, args.output)
    data = AllMatch(args.root, AllMatchInputs(args.root / "inputs"))
    settings = load(CONDITIONS["e036-d"]).events
    assert settings is not None and settings.table_sha256 is not None
    table = EventTable(args.events, settings.table_sha256, data.source.manifest_sha)
    body, _ = Body.load(Path("ckpt"), torch.device("cpu"))
    rows = {f"{r['clip']}-{r['camera']}": r for r in data.training_rows()[0]}
    kinds: dict[str, Scheme] = dict(orders()) if args.lossless else schemes(steps)
    for view in args.views:
        if view not in (*LOCAL, *STORED):
            raise ValueError(f"{view} is not in the sample of E037")
        name, _, flipped = view.partition("/")
        v = data.view(rows[name])
        v = mirrored(v) if flipped else v
        e = Example(v.row, v.table, v.labels, torch.empty(0), player_slots=v.slots)
        where = regions(e, body.skeleton(e.target()), table.of(e))
        if view in STORED:
            version = "allmatch-vitb21-flip-v1" if flipped else "allmatch-vitb21-v1"
            path = args.stored / version / name / "features.safetensors"
        else:
            path = args.encoded / f"{name}.pt"
        grid = read(path)
        if len(grid) != len(where["all"]):
            raise ValueError(f"{path}: {len(grid)} grids of {e.frames} frames")
        source = file_sha256(path)
        with TemporaryDirectory(dir=args.work) as work:
            found = measure(grid, source, where, kinds, Path(work))
        result: Row = dict(
            view=view, match=v.row["match"], frames=e.frames, bf16_bytes=grid.nbytes
        )
        if not args.lossless:
            own = dict(relative=rounding(grid))
            result |= dict(rounding=by_region(own, where), channels=of_channels(grid))
        result |= dict(source_sha256=source, schemes=found)
        kind = "lossless" if args.lossless else "lossy"
        save_json(result, args.output / kind / f"{view.replace('/', '-')}.json")


if __name__ == "__main__":
    main()
