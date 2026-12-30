"""Do shared rotary positions leave every bit of the features, and what do they save?

The encoder reads whole training videos, as they are and mirrored, in the way of the
training (``Redraw.encode``): once with the released attention and once with
``share_rotations``. Then the output of every block is compared for a window of each length.

The numbers are of this GPU and this version of PyTorch. A training compares its first
grids with stored ones for itself.
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.nn.attention import sdpa_kernel

from src.tasks.mono_scene_fm.features import encoders
from src.tasks.mono_scene_fm.features.backbones import backbone
from src.tasks.mono_scene_fm.features.rotation import share_rotations
from src.tasks.mono_scene_fm.redraw.scene import Redraw
from src.tasks.mono_scene_fm.redraw.timing import Bench
from src.tasks.mono_scene_fm.selfcorrect.job import BACKENDS, nothing_is_drawn
from src.utils.io import save_json


def equal(a: Tensor, b: Tensor) -> bool:
    if not a.dtype == b.dtype == torch.bfloat16:
        raise ValueError(f"Expected BF16, found {a.dtype} and {b.dtype}")
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def outputs(redraw: Redraw, frames: Tensor) -> list[Tensor]:
    """Of every block, for one window."""
    found: list[Tensor] = []

    def keep(_module: Any, _inputs: Any, output: Any) -> None:
        found.append(output[0] if isinstance(output, tuple) else output)

    hooks = [block.register_forward_hook(keep) for block in redraw.encoder.blocks]
    redraw.encode(frames)
    for hook in hooks:
        hook.remove()
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allmatch", type=Path, required=True, help="has videos/")
    parser.add_argument("--cache", type=Path, required=True, help="has the encoder")
    parser.add_argument("--ckpt", type=Path, default=Path("ckpt"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    bench = Bench(args.allmatch, args.cache, args.ckpt)
    bench.rows = {
        f"{row['clip']}-{row['camera']}": row
        for row in bench.train
        if bench.source.video(row).path.exists()
    }
    if not bench.rows:
        raise FileNotFoundError(f"No training video under {args.allmatch}")
    shared = copy.deepcopy(bench.encoder)
    share_rotations(shared)
    config = backbone("vjepab")
    both = {
        name: Redraw(config, model, bench.bodies, nothing_is_drawn)
        for name, model in (("released", bench.encoder), ("shared", shared))
    }
    report: dict[str, Any] = dict(
        passed=False,
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0),
        videos=[],
        blocks=[],
    )

    def encode(name: str, frames: Tensor) -> tuple[Tensor, float]:
        # Neither of the two finds more of the memory in use than the other.
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        start = time.perf_counter()
        grid = both[name].encode(frames)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        return grid.cpu(), seconds

    with sdpa_kernel(BACKENDS):
        for name in bench.rows:
            original = bench.frames(name)
            for mirrored in (False, True):
                frames = original.flip(2) if mirrored else original
                windows = len(encoders.video_windows(config, len(frames)))
                first = "released", "shared"
                order = first if len(report["videos"]) % 2 else first[::-1]
                encode(order[0], frames[:32])  # the clocks of the GPU, and the kernels
                found = {key: encode(key, frames) for key in order}
                row = dict(
                    name=name,
                    mirrored=mirrored,
                    frames=len(frames),
                    windows=windows,
                    same_bits=equal(found["released"][0], found["shared"][0]),
                    **{
                        f"{key}_seconds": seconds for key, (_, seconds) in found.items()
                    },
                )
                report["videos"].append(row)
                print(row, flush=True)
                for length in (32, 1):
                    a, b = (outputs(both[key], frames[:length]) for key in first)
                    report["blocks"].append(
                        dict(
                            name=name,
                            mirrored=mirrored,
                            frames=length,
                            same_bits=[equal(x, y) for x, y in zip(a, b, strict=True)],
                        )
                    )
    seconds = {
        key: sum(row[f"{key}_seconds"] for row in report["videos"])
        for key in ("released", "shared")
    }
    count = sum(row["windows"] for row in report["videos"])
    report.update(
        seconds=seconds,
        windows=count,
        saved=1 - seconds["shared"] / seconds["released"],
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        passed=all(row["same_bits"] for row in report["videos"])
        and all(all(row["same_bits"]) for row in report["blocks"]),
    )
    save_json(report, args.output)
    print({k: v for k, v in report.items() if k not in ("videos", "blocks")})
    if not report["passed"]:
        raise SystemExit("The shared rotations change the features")


if __name__ == "__main__":
    main()
