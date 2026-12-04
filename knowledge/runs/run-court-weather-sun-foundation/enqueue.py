"""Validate production inputs and enqueue a fit with its dependent real val."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
from pathlib import Path

import production
from fit_validation import check_memory_probes
from readiness import QA_SHA_FIELD, load_publication

from src.utils.training_queue import read_completion

QUEUE = Path("/home/kamimura/projects/tennis-lab/.training_queue")
REPO_ROOT = Path(__file__).resolve().parents[3]
PYTHON = str(REPO_ROOT / ".venv/bin/python")
SCRIPT = Path("knowledge/runs/run-court-weather-sun-foundation")
ENV = (
    "PYTHONPATH=.",
    "OPENBLAS_NUM_THREADS=1",
    "OMP_NUM_THREADS=1",
    "MKL_NUM_THREADS=1",
    "PYTHONDONTWRITEBYTECODE=1",
)


def stage_command(
    args: argparse.Namespace, stage: str, after_fit: str | None = None
) -> str:
    stage_name = f"{production.run_name(args.condition)}-{stage}"
    cmd = [
        "/usr/bin/timeout",
        "--foreground",
        "--signal=TERM",
        "--kill-after=20s",
        "59m",
        "/usr/bin/systemd-run",
        "--user",
        "--quiet",
        "--scope",
        "-p",
        "MemoryMax=10G",
        "-p",
        "MemorySwapMax=0",
        "--",
        "/usr/bin/env",
        f"TRAINING_QUEUE_DIR={args.queue}",
        *ENV,
        PYTHON,
        "-B",
        "-u",
        str(SCRIPT / "resource_guard.py"),
        "--report",
        str(args.campaign / "telemetry" / f"{stage_name}.json"),
        "--",
        PYTHON,
        "-B",
        "-u",
        str(SCRIPT / "production.py"),
        stage,
        "--condition",
        args.condition,
        "--campaign",
        str(args.campaign),
        "--checkpoint-root",
        str(args.checkpoint_root),
        "--external-asset-root",
        str(args.external_asset_root),
        "--queue",
        str(args.queue),
    ]
    if args.condition != "A0":
        cmd.extend(
            ("--variant-sha256", args.variant_sha256, "--qa-sha256", args.qa_sha256)
        )
    elif stage == "fit":
        cmd.extend(("--after-probes", *args.after_probes))
    if after_fit is not None:
        cmd.extend(("--after-fit", after_fit))
    return shlex.join(cmd)


def queue_add(args: argparse.Namespace, stage: str, command: str) -> str:
    attempt = production.A0_ATTEMPT if args.condition == "A0" else 1
    tag = f"i2710-court-weather-sun-{args.condition.lower()}-{stage}"
    if attempt > 1:
        tag += f"-r{attempt}"
    result = subprocess.check_output(
        [
            "/usr/bin/bash",
            str(REPO_ROOT / ".agents/skills/training-queue/scripts/training_queue.sh"),
            "add",
            command,
            "--resource",
            "all",
            "--provider",
            "codex",
            "--session",
            args.session,
            "--issue",
            "2710",
            "--name",
            tag,
            "--idempotency-key",
            f"i2710/weather-sun-v1/{args.condition}-s42/{stage}-{attempt}",
        ],
        text=True,
    )
    job = result.strip().removeprefix("queued: ")
    if (
        not result.startswith("queued: ")
        or Path(job).name != job
        or not job.endswith(".job")
    ):
        raise ValueError(f"Unexpected queue registration response: {result!r}")
    print(result.strip(), flush=True)
    return job


def submit(args: argparse.Namespace) -> tuple[str, str]:
    production.check_environment(args)
    for name in ("checkpoint_root", "external_asset_root"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    if args.condition == "A0":
        preflight_a0_retry(args)
    else:
        _, publication = load_publication(args.campaign / "inputs", args.condition)
        args.variant_sha256 = publication.get("variant_sha256")
        args.qa_sha256 = publication.get(QA_SHA_FIELD)
    production.check_inputs(args)

    # Add fit first so FIFO runs it before the val job, which also checks its
    # terminal state, successful receipt and exact checkpoint at execution.
    fit_job = queue_add(args, "fit", stage_command(args, "fit"))
    val_job = queue_add(args, "val", stage_command(args, "val", after_fit=fit_job))
    return fit_job, val_job


def preflight_a0_retry(args: argparse.Namespace) -> None:
    if len(set(args.after_probes)) != 2:
        raise ValueError("Provide two distinct validation probe jobs.")
    completions = [read_completion(args.queue, job) for job in args.after_probes]
    for job, completion in zip(args.after_probes, completions, strict=True):
        if completion is None and not any(
            (args.queue / state / job).is_file() for state in ("jobs", "running")
        ):
            raise FileNotFoundError(f"The validation probe was not registered: {job}")
    if all(completion is not None for completion in completions):
        check_memory_probes(args.campaign, args.queue, args.after_probes)
    earlier = (
        args.campaign
        / f"runs/A0-s{production.SEED}/logs/version_0/checkpoints"
        / production.CHECKPOINT
    )
    production.check_sha(earlier, production.A0_PREVIOUS_SHA)
    name = production.run_name("A0")
    for target in (
        args.campaign / "runs" / name,
        args.campaign / "evaluation" / name / "val",
        *(
            args.campaign / "telemetry" / f"{name}-{stage}.json"
            for stage in ("fit", "val")
        ),
    ):
        if target.exists():
            raise FileExistsError(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--checkpoint-root", required=True, type=Path)
    parser.add_argument("--external-asset-root", required=True, type=Path)
    parser.add_argument("--condition", required=True, choices=production.CONDITIONS)
    parser.add_argument(
        "--after-probes", nargs=2, metavar=("CONTROL_JOB", "SERIAL_JOB")
    )
    parser.add_argument(
        "--session",
        default=os.environ.get("CODEX_SESSION_ID") or os.environ.get("CODEX_THREAD_ID"),
    )
    args = parser.parse_args()
    if not args.session:
        parser.error("Provide the queue attribution with --session.")
    if bool(args.after_probes) != (args.condition == "A0"):
        parser.error(
            "Exactly the A0 retry requires --after-probes CONTROL_JOB SERIAL_JOB."
        )
    args.queue = QUEUE
    submit(args)


if __name__ == "__main__":
    main()
