"""Run independent experiments within one exclusive allocation."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from src.utils.io import save_json

from ..configuration.experiments import experiments


@dataclass(frozen=True)
class Job:
    name: str
    run: str | None


def parse_jobs(items: list[str], stage: str) -> list[Job]:
    known = experiments()
    jobs = []
    for item in items:
        name, sep, run = item.partition("@")
        if name not in known or (
            sep and not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[a-f0-9]{4}", run)
        ):
            raise ValueError(f"Invalid experiment or source run: {item}")
        if stage == "evaluate-group" and not sep:
            raise ValueError("Evaluation requires NAME@TRAIN_RUN")
        jobs.append(Job(name, run or None))
    if not jobs or len({j.name for j in jobs}) != len(jobs):
        raise ValueError("Expected distinct experiments")
    return jobs


def supervise(
    jobs: list[Job], parallel: int, launch: Callable[[Job], int]
) -> list[dict]:
    if not 1 <= parallel <= 3:
        raise ValueError("Expected 1, 2 or 3 processes")

    def execute(job: Job) -> dict:
        tic = time.monotonic()
        try:
            code = launch(job)
            error = None
        except Exception as exc:
            error = repr(exc)
            code = 1
        status = dict(
            experiment=job.name,
            source_run=job.run,
            returncode=code,
            error=error,
            seconds=time.monotonic() - tic,
        )
        print(json.dumps(status), flush=True)
        return status

    # Only the supervisor uses threads. Each training process owns its CUDA
    # context, RNGs and optimizer. A hard crash cannot break the other runs.
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        return list(pool.map(execute, jobs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["train-group", "evaluate-group", "time-group"]
    )
    parser.add_argument("teacher")
    parser.add_argument("parallel", type=int, choices=[1, 2, 3])
    parser.add_argument("experiments", nargs="+")
    args = parser.parse_args()
    jobs = parse_jobs(args.experiments, args.stage)
    output = Path(os.environ["TENNIS_MEIJI_IA_OUTPUT_DIR"])
    if args.stage == "time-group":
        if len(jobs) != 1 or jobs[0].run or args.parallel != 3:
            parser.error("time-group measures 1/2/3 copies of one fresh experiment")
        from ..training.benchmark import benchmark

        benchmark(jobs[0].name, args.teacher, output)
        return
    stage = args.stage.removesuffix("-group")

    def launch(job: Job) -> int:
        command = [
            sys.executable,
            "-u",
            "-m",
            "src.tasks.mono_scene_fm.scripts.flow",
            stage,
            "configured",
            args.teacher,
            job.name,
        ]
        if job.run:
            command.append(job.run)
        return subprocess.run(command, check=False).returncode

    statuses = supervise(jobs, args.parallel, launch)
    successful = [output / s["experiment"] for s in statuses if s["returncode"] == 0]
    failed = len(successful) != len(jobs)
    save_json(
        dict(stage=args.stage, parallel=args.parallel, runs=statuses, failed=failed),
        output / "group.json",
    )
    if failed:
        # The normal output wrapper publishes only on success. Preserve
        # completed evaluations as well as the individually published checkpoints.
        remote = os.environ["TENNIS_MEIJI_IA_DRIVE_OUTPUTS"]
        for path in [*successful, output / "group.json"]:
            subprocess.run(
                [
                    "rclone",
                    "copyto" if path.is_file() else "copy",
                    "--checksum",
                    "--no-traverse",
                    str(path),
                    f"{remote}/{path.name}",
                ],
                check=True,
            )
        raise SystemExit(1)
    if stage == "evaluate":
        from ..evaluation.compare import compare

        save_json(compare(successful), output / "paired.json")


if __name__ == "__main__":
    main()
