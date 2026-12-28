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
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from src.utils.io import save_json

from ..allmatch.job import check_first, checked
from ..configuration.experiments import experiments
from ..training.disk import MB_PER_S
from ..training.ending import RECORD_SECONDS, end_failed, publish
from ..training.placement import PreparedData, prepare_group, spawn_and_join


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


def require_shared_gpu(parser: argparse.ArgumentParser) -> None:
    # The LSF supervisor checks that the host has a single physical GPU.
    try:
        mode = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_mode", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.PIPE,
            timeout=8,
        ).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        parser.error(f"Cannot verify GPU compute_mode for parallel runs: {exc}")
    if mode != "Default":
        parser.error(
            f"GPU compute_mode={mode!r}. Parallel runs require Default. "
            "Exclusive_Process allows only one GPU process. "
            "Submit with --gpu-mode shared (j_exclusive=yes)."
        )


def main() -> None:
    # Close parent mappings after all workers join, including on exceptions.
    with ExitStack() as resources:
        _run(resources)


def _run(resources: ExitStack) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["train-group", "evaluate-group", "time-group"]
    )
    parser.add_argument("teacher")
    parser.add_argument("parallel", type=int, choices=[1, 2, 3])
    parser.add_argument("--feature-placement", choices=["host", "gpu", "pinned"])
    parser.add_argument(
        "--web-val", action="store_true", help="evaluate-group: also score E026 Web val"
    )
    parser.add_argument(
        "--meiji-val",
        action="store_true",
        help="evaluate-group: also score the E028 recordings",
    )
    parser.add_argument(
        "--read-limit",
        type=float,
        help=f"all matches only: MB/s from the shared disk, {MB_PER_S:g} if not given",
    )
    parser.add_argument("experiments", nargs="+")
    args = parser.parse_args()
    placement = args.feature_placement
    if args.web_val and args.stage != "evaluate-group":
        parser.error("--web-val is for evaluate-group only")
    if args.meiji_val and args.stage != "evaluate-group":
        parser.error("--meiji-val is for evaluate-group only")
    if args.stage == "evaluate-group":
        if placement is not None:
            parser.error("evaluate-group does not use --feature-placement")
    elif placement is None:
        parser.error(
            "train-group and time-group require --feature-placement gpu|pinned|host"
        )
    jobs = parse_jobs(args.experiments, args.stage)
    if args.stage == "time-group" and (len(jobs) != 1 or jobs[0].run):
        parser.error("time-group requires a single fresh experiment")
    configs = experiments()
    allmatch = any(configs[job.name].allmatch_version for job in jobs)
    if allmatch and (len(jobs) != 1 or args.parallel != 1):
        parser.error("The run on all matches has its job for itself")
    if args.read_limit is not None and not (allmatch and args.read_limit > 0):
        parser.error("--read-limit is above 0 and for the run on all matches")
    if allmatch and args.stage == "time-group":
        parser.error("train-group times the run on all matches before it starts")
    # A resident producer holds a CUDA context even with a single consumer.
    if args.parallel >= 2 or placement in ("gpu", "pinned"):
        require_shared_gpu(parser)
    output = Path(os.environ["TENNIS_MEIJI_IA_OUTPUT_DIR"])
    prepared: dict[str, PreparedData] = {}
    limits = {} if args.read_limit is None else {"read_limit": args.read_limit}
    if placement is not None:
        try:
            source, prepared = prepare_group(
                [job.name for job in jobs],
                args.teacher,
                placement,
                timing=args.stage == "time-group",
                parallel=args.parallel,
                resources=resources,
                **limits,
            )
        except MemoryError as exc:
            save_json(
                dict(
                    stage=args.stage,
                    feature_placement=placement,
                    failed=True,
                    error=str(exc),
                ),
                output / "summary.json",
            )
            raise SystemExit(str(exc)) from exc
        if args.stage == "time-group":
            from ..training.benchmark import benchmark

            name = jobs[0].name
            benchmark(name, args.teacher, output, args.parallel, source, prepared[name])
            return
    stage = args.stage.removesuffix("-group")
    if allmatch and stage == "train" and jobs[0].run is None:
        name = jobs[0].name
        check = check_first(name, output, prepared[name])
        if not check["passed"]:
            report = dict(stage=args.stage, failed=True, runs=[], check=check)

            def refused() -> None:
                publish([*checked(output), save_json(report, output / "summary.json")])

            end_failed(refused, f"{name} did not start: {'; '.join(check['reasons'])}")

    def launch(job: Job) -> int:
        argv = [stage, "configured", args.teacher, job.name]
        if job.run:
            argv.append(job.run)
        if args.web_val:
            argv.append("--web-val")
        if args.meiji_val:
            argv.append("--meiji-val")
        if args.read_limit is not None and stage == "evaluate":
            argv.append(f"--read-limit={args.read_limit:g}")
        if stage == "train":
            from .flow import main as run_flow

            status: int = spawn_and_join(run_flow, argv, prepared[job.name])
            return status
        command = [
            sys.executable,
            "-u",
            "-m",
            "src.tasks.mono_scene_fm.scripts.flow",
            *argv,
        ]
        return subprocess.run(command, check=False).returncode

    statuses = supervise(jobs, args.parallel, launch)
    successful = [output / s["experiment"] for s in statuses if s["returncode"] == 0]
    failed = len(successful) != len(jobs)
    report = dict(
        stage=args.stage, parallel=args.parallel, runs=statuses, failed=failed
    )
    if prepared:
        report["feature_placement"] = placement
        report["feature_data"] = {
            "+".join(
                [f.version for f in data.verified.specs]
                + (["skeleton"] if configs[name].skeleton else [])
                + (
                    [configs[name].ball_version or "ball_2d"]
                    if configs[name].ball_2d
                    else []
                )
                + ([data.web.source.version] if data.web is not None else [])
                + ([data.meiji.identity["version"]] if data.meiji is not None else [])
            ): data.summary()
            for name, data in prepared.items()
        }

    def last() -> None:
        # Preserve completed evaluations as well as the individually published checkpoints.
        publish([*checked(output), *save(), *successful])

    def save() -> list[Path]:
        return [save_json(report, output / f"{k}.json") for k in ("summary", "group")]

    if failed:
        # Finished evaluations of the other groups may need longer on their way.
        end_failed(last, 1, RECORD_SECONDS if allmatch else None)
    save()
    # ``allmatch.tables`` scores the run on all matches, from its predictions as they are.
    if stage == "evaluate" and not allmatch:
        from ..evaluation.compare import compare

        save_json(compare(successful), output / "paired.json")
        if args.web_val:
            from ..evaluation.web import compare_web

            save_json(compare_web(successful), output / "web_paired.json")


if __name__ == "__main__":
    main()
