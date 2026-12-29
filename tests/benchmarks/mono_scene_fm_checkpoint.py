"""Does the ``Saver`` of a commit write what the GPU held, while the updates go on?

The code of the commit is taken out of git into a temporary directory, and trains there:
the network of a condition in its real size, on short random views, with random grids in
place of the drawings. ``training/snapshot.py`` compares the first checkpoint, as in the
check before a training. It is that of this checkout, as the commit may be older. Then it
does so again with a ``copied`` that copies nothing, which has to be found.

Each of the two has a process of its own: a run that is stopped by an exception leaves its
network on the GPU until Python's collector comes by. The report has the first one as soon
as it has ended. No data and no weights of a run are read, and nothing else is left.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = Path("src/tasks/mono_scene_fm/training/snapshot.py")
TIMES = 48, 64, 80  # of the views
SAVED = 4  # updates before the checkpoint. The run ends once it is written
UPDATES = 400
GPU_BYTES = 10e9
AS_IT_IS, WITHOUT = VARIANTS = "as-it-is", "without-a-copy"


def git(*arguments: str) -> bytes:
    return subprocess.run(
        ["git", *arguments], cwd=ROOT, check=True, capture_output=True
    ).stdout


def keep(report: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(report, indent=2) + "\n")


def outside(options: argparse.Namespace) -> int:
    commit = (
        git("rev-parse", "--verify", f"{options.commit}^{{commit}}").decode().strip()
    )
    report: dict[str, Any] = dict(
        passed=False, commit=commit, condition=options.condition
    )
    keep(report, options.output)
    with TemporaryDirectory(dir=options.work, prefix="checkpoint-") as temp:
        root = Path(temp).resolve()
        tree = root / "tree"
        tree.mkdir()
        wanted = "src", "tests/__init__.py", "tests/support"
        files = git("archive", "--format=tar", commit, *wanted)
        subprocess.run(["tar", "-xf", "-"], cwd=tree, input=files, check=True)
        shutil.copy(ROOT / SNAPSHOT, tree / SNAPSHOT)
        paths = dict(PYTHONPATH=str(tree), PYTHONDONTWRITEBYTECODE="1")
        for variant in VARIANTS:
            found = root / f"{variant}.json"
            command = [sys.executable, str(Path(__file__).resolve())]
            command += ["--commit", commit, "--condition", options.condition]
            command += ["--output", str(found), "--work", str(root)]
            command += ["--inside", variant]
            command += ["--small"] * options.small
            code = subprocess.run(command, cwd=tree, env=os.environ | paths).returncode
            part = json.loads(found.read_bytes()) if found.exists() else {}
            passed = code == 0 and part.get("passed", False)
            report[variant] = part | dict(returncode=code, passed=passed)
            keep(report, options.output)
    report["passed"] = all(report[v]["passed"] for v in VARIANTS)
    keep(report, options.output)
    for variant in VARIANTS:
        part = report[variant]
        text = f"{variant}: exit code {part['returncode']}"
        for row in part.get("checkpoints", []):
            text += (
                f", {len(row['different'])} of {row['items']} items differ, "
                f"{row['updates_before_the_write']} updates before the write changed "
                f"{row['tensors_changed_by_them']} of {row['tensors']} tensors"
            )
        print(f"{text}: {'as expected' if part['passed'] else 'NOT AS EXPECTED'}")
    print("PASSED" if report["passed"] else "FAILED")
    return 0 if report["passed"] else 1


def inside(options: argparse.Namespace) -> int:
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from src.tasks.mono_scene_fm.selfcorrect import run as module
    from src.tasks.mono_scene_fm.selfcorrect.config import CONDITIONS, load
    from src.tasks.mono_scene_fm.selfcorrect.data import FLIPPED
    from src.tasks.mono_scene_fm.training import saving, snapshot
    from src.tasks.mono_scene_fm.training.data import Dataset, Example
    from src.tasks.mono_scene_fm.training.recovery import Stopped, StoppingStore
    from src.tennis_scene.analytics.ingest.input_files import file_sha256
    from tests.support.tasks.mono_scene_fm import selfcorrect as support

    run: Any = module  # that of the commit
    tree = Path.cwd()
    if not Path(run.__file__).is_relative_to(tree):
        raise RuntimeError(f"The code is not that of the commit: {run.__file__}")
    device = torch.device("cpu" if options.small else "cuda:0")
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_BYTES / total))
    # Since E and A may train side by side, a run is one of several conditions.
    several = hasattr(run, "Condition")
    short: dict[str, Any] = dict(
        updates=UPDATES,
        warmup_updates=2,
        checkpoint_every=SAVED,
        validate_every=UPDATES,
    )
    if options.small:
        cfg = support.tiny(options.condition, **short)
    else:
        cfg = load(CONDITIONS[options.condition]).model_copy(update=short)
        cfg = support.decided(cfg) if several else cfg

    def grids(frames: int, seed: int, place: torch.device) -> torch.Tensor:
        rng = torch.Generator(device=place).manual_seed(seed)
        shape = (frames + 1) // 2, *cfg.features.grid, cfg.features.dim
        return torch.randn(shape, generator=rng, device=place).bfloat16()

    def view(i: int, mirrored: bool) -> Example:
        plain = support.example(TIMES[i], support.DOUBLES, i, f"clip_{i:03}")
        row = dict(plain.row, times=plain.frames) | (
            {FLIPPED: True} if mirrored else {}
        )
        features = grids(plain.frames, 10 * i + mirrored, torch.device("cpu"))
        return replace(plain, row=row, features=features)

    class Film:
        def __init__(self, rows: Any) -> None:
            self.times = [row["times"] for row in rows]
            self.totals: dict[str, float] = {}

        def __call__(self, steps: Any) -> Iterator[torch.Tensor]:
            for step in steps:
                shape = self.times[step.view], 1
                yield torch.zeros(shape, dtype=torch.uint8, device=device)

    def redraw(scene: Any, *_: Any) -> torch.Tensor:
        # The CPU has no autocast to mix the types.
        drawn = grids(len(scene.ball), 7, device)
        return drawn.float() if options.small else drawn

    views = [view(i, mirrored) for mirrored in (False, True) for i in range(len(TIMES))]
    stats = support.statistics_of(views[0])
    data = Dataset(views, views[:1], dict(version="random"), pinned=True, stats=stats)
    parts = run.Parts(support.Sticks(), redraw, Film, redraw)
    if several and cfg.events is not None:
        from tests.support.tasks.mono_scene_fm.rally import EveryClip

        parts = replace(parts, events=EveryClip())

    if several:

        def train(store: Any, found: list[dict[str, Any]]) -> None:
            watched = partial(snapshot.Watched, found=found)
            run.train([run.Condition(cfg, parts)], data, store, "none", device, watched)

    else:
        # There, the ``Saver`` takes the state itself and not a list of one.
        base: Any = saving.Saver
        save, write = base.save, base._write
        base.save = lambda self, states, *, last: save(self, *states, last=last)
        base._write = lambda self, states, *, last: write(self, *states, last=last)

        class Watched(snapshot.Watched):
            def save(self, state: Any, *, last: bool) -> None:
                super().save([state], last=last)

            def _write(self, state: Any, *, last: bool) -> list[Path]:
                return super()._write([state], last=last)

        def train(store: Any, found: list[dict[str, Any]]) -> None:
            run.Saver = partial(Watched, found=found)
            run.train(cfg, data, store, "none", device, parts=parts)

    if options.inside == WITHOUT:
        saving.copied = lambda states: states
    found: list[dict[str, Any]] = []
    root, start = options.output.with_suffix(""), time.monotonic()
    try:
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            train(StoppingStore(root), found)
    except Stopped:
        pass
    else:
        raise RuntimeError("The run went past its first checkpoint")
    rows = [json.loads(line) for line in next(root.rglob("metrics.jsonl")).open()]
    size = sum(file.stat().st_size for file in root.rglob("*.ckpt"))
    shutil.rmtree(root)
    reasons = snapshot.failures(found, 1)
    seen = any("does not hold" in reason for reason in reasons)
    report = dict(
        passed=seen if options.inside == WITHOUT else not reasons,
        reasons=reasons,
        checkpoints=found,
        checkpoint_bytes=size,
        updates=len(rows),
        peak_reserved_bytes=max((r.get("peak_reserved", 0) for r in rows), default=0),
        seconds=time.monotonic() - start,
        width=cfg.width,
        snapshot_sha256=file_sha256(tree / SNAPSHOT),
        saving_sha256=file_sha256(Path(saving.__file__)),
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    )
    keep(report, options.output)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--condition", required=True, help="such as e036-b")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True, help="has 2.6 GB left")
    parser.add_argument(
        "--small", action="store_true", help="a tiny network on the CPU"
    )
    parser.add_argument("--inside", choices=VARIANTS, help=argparse.SUPPRESS)
    options = parser.parse_args()
    return outside(options) if options.inside is None else inside(options)


if __name__ == "__main__":
    raise SystemExit(main())
