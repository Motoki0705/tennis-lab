"""``LASTING`` for some views of match_001, on a GPU of 16 GB beside the server.

``job`` needs the stored films and grids of all views. Here a view comes from its video,
which has to give the pixels that were stored, and the encoder of the drawings makes its
features. On another kind of GPU they are not the stored ones: of the one view that was
compared, half of the tokens were off by more than 1.7 percent. Where a stored grid is at
hand, the difference is written down.

Nor is the noise that of the server, although the seed is. ``torch.randn`` deals its values
out by the number of threads that the GPU runs at once, so those of the players differ
after the first hundred frames or so. No error here may be compared with one of the server.
The registered generation is made again beside the others, as the path of ``CARRIED``, from
the same noise, and all differences are to that one.

Of every validation clip that the GPU can hold, one camera is generated. That is a first
look, and nothing is chosen from it, see E035.md.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Generator, Iterable, Sequence
from hashlib import sha256
from pathlib import Path
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.nn.attention import sdpa_kernel

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json

from ..allmatch.inputs import AllMatchInputs
from ..evaluation.body import Body
from ..features.inputs import Row
from ..features.store import example_key
from ..redraw.film import VERSION as FRAMES
from ..redraw.film import Film
from ..training.data import Example
from ..training.disk import SharedDisk, inspect, read
from . import job
from .cause_tables import VAL
from .config import load
from .data import Grids, Views
from .lasting_tables import LABELS, generations, of_set, of_the_set
from .order import Step
from .run import finished
from .score import LASTING, generate
from .stored import difference

CAMERA = "cam1"
LONGEST = 523  # frames. The next longer clip has 759, for which 16 GB are not enough


def chosen(data: Views) -> list[Row]:
    rows = data.scored_rows()[VAL]
    return [r for r in rows if r["camera"] == CAMERA and r["frames"] <= LONGEST]


class Videos:
    """Hands out the frames like ``Film``, from the videos of the views."""

    def __init__(self, data: Views, videos: Path, device: torch.device):
        self.source = AllMatchInputs(
            data.source.directory, videos, digest=data.source.manifest_sha
        )
        self.frames, self.device = data.frames, device

    def decode(self, row: Row) -> Tensor:
        """uint8 [T,448,768,3] on the device."""
        rgb: NDArray[np.uint8] = self.source.decode(row, self.source.read(row))
        if sha256(rgb).hexdigest() != self.frames.record(row)["rgb_sha256"]:
            raise ValueError(f"{row['file']}: other pixels than were stored")
        return torch.from_numpy(rgb).to(self.device)

    def film(self, rows: Sequence[Row]) -> Film:
        def frames(steps: Iterable[Step]) -> Generator[Tensor]:
            for step in steps:
                yield self.decode(rows[step.view])

        return cast(Film, frames)


def run(
    inputs: Path,
    versions: Path,
    videos: Path,
    weights: Path,
    checkpoints: Path,
    cache: Path,
    output: Path,
    device: torch.device,
) -> Row:
    """``inputs`` has those of the views and their teacher. Of the frames and the features
    ``versions`` has at least the manifests, which the weights are bound to."""
    start, cfg = time.monotonic(), load()
    output.mkdir(parents=True)
    data = Views(inputs, frames=versions / FRAMES)
    grids = Grids(data, cfg, root=versions)
    identity = data.identity(grids)
    network, stats, saved = finished(weights, cfg, identity, device, cfg.scored_ema)
    body, body_sha256 = Body.load(checkpoints, device)
    source = Videos(data, videos, device)
    parts = job.parts_from(checkpoints, cache, source.film, device)

    examples, encoded = [], []
    for row in chosen(data):
        view = data.view(row)
        grid = parts.encode(source.decode(row)).cpu()
        examples.append(
            Example(view.row, view.table, view.labels, grid, player_slots=view.slots)
        )
        if (grids.plain.root / example_key(row) / "features.safetensors").exists():
            stored = read(inspect(grids.find(row, view.table).file, SharedDisk()))
            encoded.append(dict(name=example_key(row), **difference(grid, stored)))
        print("encoded", example_key(row), flush=True)
    info = dict(
        commit=job.commit(),
        config=cfg.record(),
        dataset=identity,
        training_commit=saved["commit"],
        source_sha256=file_sha256(weights),
        generation_weights=f"ema {cfg.scored_ema}",
        body_sha256=body_sha256,
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        planned=[s.name for s in LASTING],
        views=[e.name for e in examples],
        encoded_beside_stored=encoded,
    )
    save_json(info, output / job.SUMMARY)
    seen = output / job.ESTIMATES
    generate(network, stats, {VAL: examples}, parts, body, output, LASTING, seen)
    save_json(info | dict(seconds=time.monotonic() - start), output / job.SUMMARY)
    return tables(output)


def tables(output: Path) -> Row:
    main, made = generations(output, [VAL])
    labels = {s.name: label for s, label in LABELS.items()}
    result = dict(labels=labels, sets={VAL: of_the_set(VAL, main, made)})
    save_json(result, output / "local.json")
    lines = [
        "# 描き直しを読んだ後の直しを保つ生成: 手元の GPU で先に見た値",
        "",
        f"- 001 の val の、{LONGEST} フレーム以下のクリップの {CAMERA} だけ。全部の視点の値ではない。",
        "- **選ぶのにも、採用にも使わない。** 決まりは E035.md。",
        "",
        *of_set(VAL, result),
    ]
    (output / "local.md").write_text("\n".join(lines))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "versions", "videos", "weights", "checkpoints", "cache"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="a new directory")
    args = parser.parse_args()
    with torch.no_grad(), sdpa_kernel(job.BACKENDS):
        run(**vars(args), device=torch.device("cuda:0"))
    print((args.output / "local.md").read_text())


if __name__ == "__main__":
    main()
