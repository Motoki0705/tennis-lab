"""Plan or submit the resumable production B00 geometry, material and sunlight jobs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
from pathlib import Path
from typing import TypedDict

BOOTSTRAP_SHA = "5ffc81314cb8cd2dc2c9abe73aae9b41118c24309e3d265bf9da3b919496bb0f"
RUN_DIR = Path(__file__).resolve().parent
ROOT = RUN_DIR.parents[2]
QUEUE = ROOT / ".agents/skills/training-queue/scripts/training_queue.sh"


class Job(TypedDict):
    name: str
    output: str
    receipt: str
    depends_on: list[str]
    args: list[str]


def plan(root: Path, bootstrap: Path) -> list[Job]:
    jobs: list[Job] = []

    def add(stage: str, name: str, args: list[str], dependencies: list[str]) -> Path:
        output = root / name
        jobs.append(
            {
                "name": name,
                "output": str(output),
                "receipt": str(output / f"{stage}-metrics.json"),
                "depends_on": dependencies,
                "args": args,
            }
        )
        return output

    add("fixture", "fixture", ["fixture"], [])
    checkpoint = bootstrap
    previous = 620
    for stop in range(3000, 30001, 3000):
        name = f"geometry-{stop:06d}"
        output = add(
            "geometry",
            name,
            [
                "fit",
                "geometry",
                "--stop-after",
                str(stop),
                "--save-every",
                "500",
                "--resume",
                str(checkpoint),
                "--expected-start-step",
                str(previous),
            ],
            [jobs[-1]["receipt"]],
        )
        checkpoint = output / f"{name}.pt"
        previous = stop
    add(
        "visibility",
        "visibility",
        ["bake", "--checkpoint", str(checkpoint)],
        [jobs[-1]["receipt"]],
    )
    previous = 0
    for stop in range(500, 10001, 500):
        name = f"material-{stop:06d}"
        output = add(
            "material",
            name,
            [
                "fit",
                "material",
                "--stop-after",
                str(stop),
                "--save-every",
                "250",
                "--resume" if previous else "--initialize-from",
                str(checkpoint),
                "--expected-start-step",
                str(previous),
            ],
            [jobs[-1]["receipt"]],
        )
        checkpoint = output / f"{name}.pt"
        previous = stop
    add(
        "direct-sun",
        "direct-sun",
        ["probe", "--checkpoint", str(checkpoint)],
        [jobs[-1]["receipt"]],
    )
    return jobs


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_bootstrap(vendor: Path, request: Path, bootstrap: Path) -> None:
    if sha(bootstrap) != BOOTSTRAP_SHA:
        raise ValueError(
            "Resume must start with the measured B00 geometry checkpoint at step 620"
        )
    code = """
import json
from pathlib import Path
import sys
from tennis_s2.fit import options
from tennis_s2.run_state import read_checkpoint

request = json.loads(Path(sys.argv[1]).read_text())
saved = read_checkpoint(Path(sys.argv[2]))
expected = {
    "scene_sha256": request["scene_sha256"], "train_ids": request["train_ids"],
    "seed": 42, "optimization": vars(options("geometry")),
    "brdf_chunk": None, "hemisphere_key": None,
}
if (request["profile"] != "production" or len(request["train_ids"]) != 429
        or saved["step"] != 620 or saved["stage"] != "geometry" or saved["identity"] != expected):
    raise SystemExit("The 620-step checkpoint is incompatible with the production request")
"""
    subprocess.run(
        [
            str(vendor / ".venv/bin/python"),
            "-B",
            "-c",
            code,
            str(request),
            str(bootstrap),
        ],
        cwd=vendor / "source",
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )


def command(job: Job, vendor: Path, root: Path, request: Path, request_sha: str) -> str:
    checks = [shlex.join(["test", "-s", required]) for required in job["depends_on"]]
    checks.append(
        shlex.join(["printf", "%s\\n", f"{request_sha}  {request}"])
        + " | sha256sum --check --status"
    )
    gpu = shlex.join(
        [
            "systemd-run",
            "--user",
            "--scope",
            "-p",
            "MemoryMax=10G",
            "--",
            "bash",
            str(RUN_DIR / "gpu_stage.sh"),
            str(vendor),
            job["output"],
            "production",
            "--request",
            str(request),
            "--output",
            job["output"],
            "--cache",
            str(root / "cache"),
            *job["args"],
        ]
    )
    return " && ".join([*checks, gpu])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "request", "vendor", "bootstrap", "fixture-request"):
        parser.add_argument(
            f"--{flag}", type=lambda text: Path(text).resolve(), required=True
        )
    parser.add_argument("--queue-dir", type=lambda text: Path(text).resolve())
    parser.add_argument("--session")
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    if args.submit and (not args.queue_dir or not args.session):
        parser.error(
            "Submission requires the shared queue directory and worker session"
        )
    if not args.root.is_relative_to(args.vendor):
        parser.error(
            "The production output belongs below the dedicated vendor directory"
        )
    verify_bootstrap(args.vendor, args.request, args.bootstrap)
    jobs = plan(args.root, args.bootstrap)
    request_sha = sha(args.request)
    fixture_sha = sha(args.fixture_request)
    submission = [
        (
            job,
            fixture_sha,
            command(job, args.vendor, args.root, args.fixture_request, fixture_sha),
        )
        if job["name"] == "fixture"
        else (
            job,
            request_sha,
            command(job, args.vendor, args.root, args.request, request_sha),
        )
        for job in jobs
    ]
    if not args.submit:
        print(json.dumps({"request_sha256": request_sha, "jobs": jobs}, indent=2))
        return
    args.root.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TRAINING_QUEUE_DIR": str(args.queue_dir)}
    plan_sha = hashlib.sha256(
        json.dumps(submission, sort_keys=True).encode()
    ).hexdigest()
    registration = args.root / f"registrations-{plan_sha[:12]}.jsonl"
    with registration.open("a") as stream:
        for job, input_sha, shell in submission:
            name = f"i2710-r3dg-b00-{job['name']}"
            result = subprocess.run(
                [
                    "bash",
                    str(QUEUE),
                    "add",
                    shell,
                    "--name",
                    name,
                    "--provider",
                    "codex",
                    "--session",
                    args.session,
                    "--issue",
                    "2710",
                    "--resource",
                    "all",
                    "--idempotency-key",
                    f"i2710/r3dg/{plan_sha}/{job['name']}",
                ],
                cwd=ROOT,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            match = re.search(r"^queued: (\S+\.job)$", result.stdout, re.MULTILINE)
            if not match:
                raise RuntimeError(
                    f"Queue submission did not return a job ID: {result.stdout}"
                )
            record = {"job_id": match[1], "request_sha256": input_sha, **job}
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            print(match[1], flush=True)


if __name__ == "__main__":
    main()
