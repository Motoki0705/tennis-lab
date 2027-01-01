"""The training views as codes of E037, in the place of their BF16 grids.

``main`` makes the codes, without a GPU:

    python -m src.tasks.mono_scene_fm.selfcorrect.packed Q2 --allmatch ROOT --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from src.utils.io import save_json

from ..allmatch.data import Features, Located
from ..compression.cache import Cache, build
from ..features.inputs import Row
from ..generate_dataset.inputs import Arrays
from ..training.disk import MB_PER_S, SharedDisk
from .config import Config, load
from .data import Grids, Views, original


def cache_directory(scheme: str) -> Path:
    shared = Path("/hpc_share") / os.environ["USER"]
    return shared / "main-4891/cache" / f"mono-grids-{scheme}-v1"


class PackedGrids:
    """``Grids``, but the training views are codes. All others are BF16 as before."""

    def __init__(self, grids: Grids, cache: Cache):
        self.grids, self.cache, self.spec = grids, cache, grids.spec

    def find(self, row: Row, table: Arrays) -> Located:
        found = self.grids.find(row, table)
        if row["split"] != "train":
            return found
        return found._replace(file=self.cache.find(found.file))

    def identity(self) -> Row:
        """A checkpoint names how its training got the grids."""
        return self.grids.identity() | dict(packed=self.cache.identity())


def open_grids(data: Views, cfg: Config, root: Path | None = None) -> Features:
    """Those that the settings name, and nothing in place of them."""
    grids = Grids(data, cfg)
    if cfg.grids == "BF16":
        return grids
    where = cache_directory(cfg.grids) if root is None else root
    sources = grids.identity()
    return PackedGrids(
        grids, Cache(where, cfg.grids, sources, data.source.manifest_sha)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scheme", choices=("Q1", "Q2"))
    parser.add_argument("--allmatch", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--mb-per-s", type=float, default=MB_PER_S)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = Views(args.allmatch)
    grids = Grids(data, load())
    rows, _ = data.training_rows()
    files = [grids.find(r, data.source.read(original(r))).file for r in rows]
    report = build(
        cache_directory(args.scheme),
        args.scheme,
        grids.identity(),
        data.source.manifest_sha,
        files,
        SharedDisk(args.mb_per_s),
        args.workers,
    )
    output = Path(os.environ["TENNIS_MEIJI_IA_OUTPUT_DIR"])
    save_json(report, output / "conversion.json")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
