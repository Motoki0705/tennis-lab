"""Plan or submit the B00 geometry, visibility and direct-sun trace jobs."""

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

BOOTSTRAP_SHA = "c27a70f5a048062bc0d139c6c22140e484bb446414936281e266354a831360bc"
REQUEST_SHA = "0532fca735fa2ce7f6f40f2ab5b596c321b64f009ae3bed30a9a7fa3e639b814"
BOOTSTRAP_STEP = 3000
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

    checkpoint = bootstrap
    receipt = str(bootstrap.with_name("geometry-metrics.json"))
    previous = BOOTSTRAP_STEP
    for stop in range(BOOTSTRAP_STEP + 3000, 30001, 3000):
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
            [receipt],
        )
        checkpoint = output / f"{name}.pt"
        receipt = jobs[-1]["receipt"]
        previous = stop
    add(
        "visibility",
        "visibility",
        ["bake", "--checkpoint", str(checkpoint)],
        [jobs[-1]["receipt"]],
    )
    add(
        "direct-sun-trace",
        "direct-sun-v2",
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
            "Resume must start with the corrected B00 geometry checkpoint at step 3,000"
        )
    if sha(request) != REQUEST_SHA:
        raise ValueError("Production input request differs from the measured B00 request")
    receipt = json.loads(bootstrap.with_name("geometry-metrics.json").read_text())
    if (receipt["stage"], receipt["last_step"], receipt["checkpoint_sha256"]) != (
        "geometry", BOOTSTRAP_STEP, BOOTSTRAP_SHA
    ):
        raise ValueError("The bootstrap checkpoint must have matching terminal metrics")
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
        or saved["step"] != int(sys.argv[3]) or saved["stage"] != "geometry" or saved["identity"] != expected):
    raise SystemExit("The bootstrap checkpoint is incompatible with the production request")
"""
    subprocess.run(
        [
            str(vendor / ".venv/bin/python"),
            "-B",
            "-c",
            code,
            str(request),
            str(bootstrap),
            str(BOOTSTRAP_STEP),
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
            "direct-sun-v2" if job["name"] == "direct-sun-v2" else "production",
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
    for flag in ("root", "request", "vendor", "bootstrap"):
        parser.add_argument(
            f"--{flag}", type=lambda text: Path(text).resolve(), required=True
        )
    parser.add_argument("--queue-dir", type=lambda text: Path(text).resolve())
    parser.add_argument("--session")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--through", choices=("visibility", "direct-sun-v2"), default="direct-sun-v2")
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
    if args.through == "visibility":
        jobs.pop()
    else:
        diagnostic = args.vendor / "direct-sun-v2"
        native = json.loads((RUN_DIR / "vendor.json").read_text())["direct_sun_v2"]["native_build_commit"]
        if (diagnostic / "native-ready.txt").read_text().strip() != native:
            raise ValueError("Direct-sun native extensions must be built before submission")
    submission = [
        (job, command(job, args.vendor, args.root, args.request, REQUEST_SHA))
        for job in jobs
    ]
    if not args.submit:
        print(json.dumps({"request_sha256": REQUEST_SHA, "jobs": jobs}, indent=2))
        return
    submit_jobs(submission, args.root, args.queue_dir, args.session, "i2710-r3dg-b00-tnt")


def submit_jobs(
    submission: list[tuple[Job, str]], root: Path, queue_dir: Path, session: str, prefix: str,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TRAINING_QUEUE_DIR": str(queue_dir)}
    plan_sha = hashlib.sha256(
        json.dumps(submission, sort_keys=True).encode()
    ).hexdigest()
    registration = root / f"registrations-{plan_sha[:12]}.jsonl"
    with registration.open("a") as stream:
        for job, shell in submission:
            name = f"{prefix}-{job['name']}"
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
                    session,
                    "--issue",
                    "2710",
                    "--resource",
                    "all",
                    "--idempotency-key",
                    f"i2710/r3dg/{hashlib.sha256(shell.encode()).hexdigest()}",
                ],
                cwd=ROOT,
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )
            if result.returncode:
                raise RuntimeError(f"Queue submission for {job['name']} failed: {result.stderr}")
            match = re.search(r"^queued: (\S+\.job)$", result.stdout, re.MULTILINE)
            if not match:
                raise RuntimeError(
                    f"Queue submission did not return a job ID: {result.stdout}"
                )
            record = {"job_id": match[1], "request_sha256": REQUEST_SHA, **job}
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            print(match[1], flush=True)


if __name__ == "__main__":
    main()
