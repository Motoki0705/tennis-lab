"""Plan the B00 screen-gradient-only geometry continuation and its qualification."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path

from production_jobs import REQUEST_SHA, ROOT, RUN_DIR, Job, sha, submit_jobs

BOOT_STEP = 6000
FINAL_STEP = 30_000
SEGMENT = 3000
LAST_STAGE = f"geometry-{FINAL_STEP:06d}"
FIT_RECEIPT = "geometry-complete.json"
STEPS = {
    f"geometry-{step:06d}": step
    for step in range(BOOT_STEP + SEGMENT, FINAL_STEP + 1, SEGMENT)
}
POST_STAGES = {
    "capture-psnr": "capture-psnr-metrics.json",
    "direct-sun-v2": "direct-sun.json",
    "floor-layer": "receiver-sun-metrics.json",
}


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def bootstrap(vendor: Path) -> Path:
    return (
        vendor
        / "b00-density-diagnostic-v1/screen-only/geometry-006000/geometry-006000.pt"
    )


def output_root(vendor: Path) -> Path:
    return vendor / "b00-screen-gradient-geometry-v1"


def geometry_checkpoint(root: Path, step: int) -> Path:
    stage = f"geometry-{step:06d}"
    return root / stage / f"{stage}.pt"


def plan(vendor: Path) -> list[Job]:
    root = output_root(vendor)
    last_geometry = root / LAST_STAGE / FIT_RECEIPT
    receipts = {
        **dict.fromkeys(STEPS, FIT_RECEIPT),
        **POST_STAGES,
    }
    jobs = []
    for name, receipt in receipts.items():
        step = STEPS.get(name)
        if step is not None:
            previous = step - SEGMENT
            checkpoint = (
                bootstrap(vendor)
                if previous == BOOT_STEP
                else geometry_checkpoint(root, previous)
            )
            receipt_name = (
                "geometry-metrics.json" if previous == BOOT_STEP else FIT_RECEIPT
            )
            dependencies = [checkpoint.with_name(receipt_name)]
        else:
            dependencies = [last_geometry]
            if name == "floor-layer":
                dependencies.append(root / "direct-sun-v2/direct-sun.json")
        jobs.append(
            Job(
                name=name,
                output=str(root / name),
                receipt=str(root / name / receipt),
                depends_on=[str(path) for path in dependencies],
                args=[
                    str(ROOT / ".venv/bin/python"),
                    "-B",
                    str(Path(__file__).resolve()),
                    "--vendor",
                    str(vendor),
                    "--stage",
                    name,
                ],
            )
        )
    return jobs


def queue_command(job: Job) -> str:
    return shlex.join(
        [
            "/usr/bin/systemd-run",
            "--user",
            "--scope",
            "-p",
            "MemoryMax=10G",
            "--",
            "/usr/bin/timeout",
            "--signal=TERM",
            "--kill-after=5s",
            "56m",
            *job["args"],
        ]
    )


def completed_geometry(path: Path, step: int, identity: dict) -> dict:
    receipt = read(path.with_name("geometry-metrics.json"))
    settings = read(path.with_name("geometry-settings.json"))
    if (
        (receipt["stage"], receipt["first_step"], receipt["last_step"])
        != ("geometry", step - SEGMENT + 1, step)
        or Path(receipt["checkpoint"]).resolve() != path.resolve()
        or settings["identity"] != identity
        or sha(path) != receipt["checkpoint_sha256"]
    ):
        raise ValueError(
            f"Expected a completed screen-gradient geometry checkpoint at {step}"
        )
    return receipt


def verify_bootstrap(vendor: Path, request: Path) -> dict:
    if sha(request) != REQUEST_SHA:
        raise ValueError("Expected the frozen B00 production request")
    payload = read(request)
    archive_stage = next(
        row
        for row in read(RUN_DIR / "production-v2-evidence.json")["queue_runs"]
        if row["name"] == "geometry-006000"
    )
    original = vendor / "b00-production-tnt-v2/geometry-006000/geometry-settings.json"
    if sha(original) != archive_stage["settings"]["sha256"]:
        raise ValueError(
            "The official geometry settings differ from the archived recipe"
        )
    identity = read(original)["identity"]
    if (
        identity["seed"] != 42
        or identity["scene_sha256"] != payload["scene_sha256"]
        or identity["train_ids"] != payload["train_ids"]
        or identity["optimization"]["iterations"] != FINAL_STEP
        or identity["optimization"]["percent_dense"] != 0.001
    ):
        raise ValueError(
            "Expected the original B00 camera, seed and optimization contract"
        )
    identity["optimization"]["densify_grad_normal_threshold"] = None
    checked = completed_geometry(bootstrap(vendor), BOOT_STEP, identity)
    pinned = next(
        row
        for row in read(RUN_DIR / "density-diagnostic-evidence.json")["checkpoints"]
        if row["arm"] == "screen-only" and row["step"] == BOOT_STEP
    )
    if checked["checkpoint_sha256"] != pinned["checkpoint"]["sha256"]:
        raise ValueError(
            "Expected the archived screen-only bootstrap from the density comparison"
        )
    return identity


def verify_source(vendor: Path) -> None:
    pins = read(RUN_DIR / "vendor.json")
    for folder, component in (
        ("density-retrain", "density_retrain"),
        ("direct-sun-v2", "direct_sun_v2"),
    ):
        source = vendor / folder / "source"
        if subprocess.check_output(
            ["/usr/bin/git", "-C", source, "rev-parse", "HEAD"], text=True
        ).strip() != pins[component]["commit"] or subprocess.check_output(
            ["/usr/bin/git", "-C", source, "status", "--porcelain"], text=True
        ):
            raise ValueError(
                f"The pinned R3DG {folder} checkout must be ready and clean"
            )
    if (vendor / "direct-sun-v2/native-ready.txt").read_text().strip() != pins[
        "direct_sun_v2"
    ]["native_build_commit"]:
        raise ValueError("The pinned direct-sun native build is required")


def verify_trace(path: Path, geometry: dict, request: dict) -> None:
    trace = read(path)
    if (
        trace["schema"] != "r3dg_direct_sun_v2"
        or trace["checkpoint_sha256"] != geometry["checkpoint_sha256"]
        or trace["frozen_sha256"] != geometry["frozen_sha256"]
        or len(trace["lights"]) != 8
        or not isinstance(trace["passed"], bool)
        or any(
            trace[key] != request[key]
            for key in (
                "scene_sha256",
                "lighting_sha256",
                "view_sha256",
                "receiver_plan_sha256",
            )
        )
    ):
        raise ValueError(
            "The floor-layer stage requires the matching completed eight-light trace"
        )


def geometry_completion(path: Path, receipt: dict) -> dict:
    return {
        "checkpoint_sha256": receipt["checkpoint_sha256"],
        "metrics_sha256": sha(path.with_name("geometry-metrics.json")),
    }


def execute_stage(vendor: Path, request: Path, name: str, identity: dict) -> None:
    if not os.environ.get("TENNIS_RUN_ID"):
        raise ValueError("Execute a geometry stage through the training queue")
    root = output_root(vendor)
    output = root / name
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Keep the existing stage artifacts before retrying {output}")
    step = STEPS.get(name)
    previous = step - SEGMENT if step is not None else FINAL_STEP
    checkpoint = (
        bootstrap(vendor)
        if previous == BOOT_STEP
        else geometry_checkpoint(root, previous)
    )
    receipt = completed_geometry(checkpoint, previous, identity)
    if previous != BOOT_STEP and read(
        checkpoint.with_name(FIT_RECEIPT)
    ) != geometry_completion(checkpoint, receipt):
        raise ValueError("The predecessor has no matching verified completion receipt")
    digest = receipt["checkpoint_sha256"]
    if step is not None:
        mode = "density-retrain"
        args = [
            "--cache",
            str(root / "cache"),
            "fit",
            "geometry",
            "--screen-gradients-only",
            "--seed",
            "42",
            "--stop-after",
            str(step),
            "--save-every",
            "500",
            "--resume",
            str(checkpoint),
            "--expected-start-step",
            str(previous),
        ]
    elif name == "capture-psnr":
        mode = "capture-psnr"
        args = ["--checkpoint", str(checkpoint), digest]
    elif name == "direct-sun-v2":
        mode = "direct-sun-v2"
        args = [
            "--cache",
            str(root / "cache"),
            "probe",
            "--checkpoint",
            str(checkpoint),
        ]
    else:
        verify_trace(root / "direct-sun-v2/direct-sun.json", receipt, read(request))
        mode = "receiver-sun"
        args = [
            "--checkpoint",
            str(checkpoint),
            "--checkpoint-sha256",
            digest,
            "--floor-layer",
        ]

    subprocess.run(
        [
            "/bin/bash",
            str(RUN_DIR / "gpu_stage.sh"),
            str(vendor),
            str(output),
            mode,
            "--request",
            str(request),
            "--output",
            str(output),
            *args,
        ],
        check=True,
    )
    if step is not None:
        finished = geometry_checkpoint(root, step)
        measured = completed_geometry(finished, step, identity)
        if measured["input_checkpoint_sha256"] != digest:
            raise ValueError(
                "The completed geometry stage used a different predecessor"
            )
        pending = output / "geometry-complete.tmp"
        pending.write_text(json.dumps(geometry_completion(finished, measured)) + "\n")
        pending.replace(output / FIT_RECEIPT)
    elif name == "direct-sun-v2":
        subprocess.run(
            [
                str(ROOT / ".venv/bin/python"),
                "-B",
                str(RUN_DIR / "qualify_direct_sun.py"),
                "--request",
                str(request),
                "--trace-dir",
                str(output),
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(output / "direct-sun.json"),
            ],
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vendor", type=lambda value: Path(value).resolve(), required=True
    )
    parser.add_argument("--queue-dir", type=lambda value: Path(value).resolve())
    parser.add_argument("--session")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stage", choices=(*STEPS, *POST_STAGES))
    mode.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    if args.submit and (not args.queue_dir or not args.session):
        parser.error(
            "Submission requires the shared queue directory and worker session"
        )
    request = args.vendor / "requests/b00-production-v1.json"
    identity = verify_bootstrap(args.vendor, request)
    if args.stage:
        execute_stage(args.vendor, request, args.stage, identity)
        return
    verify_source(args.vendor)
    jobs = plan(args.vendor)
    submission = [(job, queue_command(job)) for job in jobs]
    if args.submit:
        submit_jobs(
            submission,
            output_root(args.vendor),
            args.queue_dir,
            args.session,
            "i2710-r3dg-screen",
        )
        return
    print(
        json.dumps(
            {
                "request_sha256": REQUEST_SHA,
                "initial_checkpoint": str(bootstrap(args.vendor)),
                "jobs": [
                    {**job, "resource": "all", "command": command}
                    for job, command in submission
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
