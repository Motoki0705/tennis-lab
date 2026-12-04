"""Validate and enqueue a published W/S variant's fit and dependent real-val jobs."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
from pathlib import Path

import production
from readiness import QA_SHA_FIELD, load_publication

QUEUE = Path("/home/kamimura/projects/tennis-lab/.training_queue")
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
    run_name = f"{args.condition}-s{production.SEED}-{stage}"
    cmd = [
        "timeout",
        "--foreground",
        "--signal=TERM",
        "--kill-after=20s",
        "59m",
        "systemd-run",
        "--user",
        "--quiet",
        "--scope",
        "-p",
        "MemoryMax=10G",
        "-p",
        "MemorySwapMax=0",
        "--",
        "env",
        f"TRAINING_QUEUE_DIR={args.queue}",
        *ENV,
        ".venv/bin/python",
        "-B",
        "-u",
        str(SCRIPT / "resource_guard.py"),
        "--report",
        str(args.campaign / "telemetry" / f"{run_name}.json"),
        "--",
        ".venv/bin/python",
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
        "--variant-sha256",
        args.variant_sha256,
        "--qa-sha256",
        args.qa_sha256,
    ]
    if after_fit is not None:
        cmd.extend(("--after-fit", after_fit))
    return shlex.join(cmd)


def queue_add(args: argparse.Namespace, stage: str, command: str) -> str:
    result = subprocess.check_output(
        [
            "bash",
            ".agents/skills/training-queue/scripts/training_queue.sh",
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
            f"i2710-court-weather-sun-{args.condition.lower()}-{stage}",
            "--idempotency-key",
            f"i2710/weather-sun-v1/{args.condition}-s42/{stage}-1",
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
    _, publication = load_publication(args.campaign / "inputs", args.condition)
    args.variant_sha256 = publication.get("variant_sha256")
    args.qa_sha256 = publication.get(QA_SHA_FIELD)
    production.check_inputs(args)

    # Add fit first so FIFO runs it before the val job, which also checks its
    # terminal state, successful receipt and exact checkpoint at execution.
    fit_job = queue_add(args, "fit", stage_command(args, "fit"))
    val_job = queue_add(args, "val", stage_command(args, "val", after_fit=fit_job))
    return fit_job, val_job


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--checkpoint-root", required=True, type=Path)
    parser.add_argument("--external-asset-root", required=True, type=Path)
    parser.add_argument("--condition", required=True, choices=production.CONDITIONS[1:])
    parser.add_argument(
        "--session",
        default=os.environ.get("CODEX_SESSION_ID") or os.environ.get("CODEX_THREAD_ID"),
    )
    args = parser.parse_args()
    if not args.session:
        parser.error("Provide the queue attribution with --session.")
    args.queue = QUEUE
    submit(args)


if __name__ == "__main__":
    main()
