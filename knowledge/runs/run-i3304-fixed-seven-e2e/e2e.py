"""Measure the fixed seven clips in paired stages under one exclusive GPU reservation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import psutil

ARMS = ("before", "after")
PHASES = ("standard", "multiview-prefix", "multiview-prepare", "multiview-run")
SLOT_SECONDS = 12600
ROOT = Path(__file__).resolve().parent


def now() -> str:
    return datetime.now(UTC).isoformat()


def read(path: Path):
    return json.loads(path.read_bytes())


def write(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def runtime_inputs() -> tuple[dict, dict]:
    plan = read(ROOT / "launch.json")
    for relative, expected in plan["sha256"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"Pinned benchmark input changed: {relative}")
    pins = read(ROOT / "inputs.json")
    invocations = {arm: read(ROOT / arm / "invocation.json") for arm in ARMS}
    if len(plan["clip_order"]) != 7 or set(plan["clip_order"]) != set(pins["clips"]):
        raise ValueError("Launch plan does not select the fixed seven clips")
    selection = f"clip_ids=[{','.join(plan['clip_order'])}]"
    for arm, args in invocations.items():
        cwd = Path(args["cwd"])
        actual = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, text=True
        ).strip()
        if actual != args["head"] or actual != pins["heads"][arm]:
            raise ValueError(f"Unexpected checkout for {arm}: {actual}")
        subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=cwd, check=True)
        if selection not in args["command"]:
            raise ValueError(f"Standard CLI target order changed for {arm}")
        case = ROOT / arm
        for row in pins["clips"].values():
            clip = case / "dataset" / row["record"]["path"]
            if (clip / "annotations").exists() or digest(clip / "clip.json") != row[
                "manifest_sha256"
            ]:
                raise ValueError(f"Expected fresh store and pinned manifest: {clip}")
        for name in (
            "dataset/videos/video_000/annotations",
            "progress",
            "prefix",
            "multiview",
            "cache",
        ):
            if (case / name).exists():
                raise ValueError(f"Expected new benchmark output: {case / name}")
    return plan, invocations


def host_samples(path: Path, stop: Event, state: dict, group: int) -> None:
    previous_time = perf_counter()
    previous_cpu = {}
    with path.open("x", encoding="utf-8", buffering=1) as log:
        while True:
            current_time = perf_counter()
            current_cpu = {}
            other = []
            for process in psutil.process_iter(
                ["pid", "name", "cpu_times", "create_time"]
            ):
                info = process.info
                times = info["cpu_times"]
                if times is None:
                    continue
                try:
                    if os.getpgid(info["pid"]) == group:
                        continue
                except ProcessLookupError:
                    continue
                identity = (info["pid"], info["create_time"])
                total = times.user + times.system
                current_cpu[identity] = total
                if identity in previous_cpu and total > previous_cpu[identity]:
                    cores = (total - previous_cpu[identity]) / (
                        current_time - previous_time
                    )
                    other.append(
                        {"pid": info["pid"], "name": info["name"], "busy_cores": cores}
                    )
            log.write(
                json.dumps(
                    {
                        "utc": now(),
                        "monotonic_s": current_time,
                        "stage": state.get("stage"),
                        "loadavg": os.getloadavg(),
                        "other_cpu_busy_cores": sum(row["busy_cores"] for row in other),
                        "other_top_processes": sorted(
                            other, key=lambda row: row["busy_cores"], reverse=True
                        )[:10],
                        "host_memory_available_bytes": psutil.virtual_memory().available,
                    }
                )
                + "\n"
            )
            previous_time, previous_cpu = current_time, current_cpu
            if stop.wait(10):
                return


def invocation(
    plan: dict, arm: str, phase: str, prepared: dict
) -> tuple[list[str], dict]:
    case = ROOT / arm
    interpreter = prepared["command"][0]
    command = [interpreter, "-B", str(ROOT / "multiview.py")]
    environment = {**prepared["environment"], "PYTHONPATH": "."}
    if phase == "standard":
        return prepared["command"], environment
    clips = [value for clip in plan["clip_order"] for value in ("--clip", clip)]
    prefix = case / "prefix"
    if phase != "multiview-run":
        environment["CUDA_VISIBLE_DEVICES"] = ""
    if phase == "multiview-prefix":
        return [
            *command,
            "prefix",
            "--pins",
            str(ROOT / "inputs.json"),
            "--standard",
            str(case / "dataset"),
            "--output",
            str(prefix),
            "--recording",
            str(case / "prefix-recording.json"),
            *[
                value
                for name, path in plan["prefix_paths"].items()
                for value in (f"--{name}", path)
            ],
            *clips,
        ], environment
    (progress,) = (case / "progress").glob("*/progress.json")
    environment["I3304_PREPARE_RECORDING"] = str(case / "prepare-recording.json")
    return [
        *command,
        phase.split("-")[1],
        "--progress",
        str(progress),
        "--output",
        str(case / "multiview"),
        "--dataset",
        str(prefix / "dataset"),
        "--tracks",
        str(prefix / "tracks"),
        "--candidates",
        str(prefix / "candidates"),
        "--players-per-side",
        "2",
        *clips,
    ], environment


def recorder_complete(path: Path, gpu: bool) -> None:
    # Match the fixed header without loading all per-batch events into the job launcher.
    with path.open("rb") as handle:
        header = handle.read(4096)
    if not re.search(rb'"status"\s*:\s*"complete"', header):
        raise ValueError(f"Incomplete inference recording: {path}")
    expected_timing = b"host_wall" if gpu else b"not_configured"
    if not re.search(rb'"gpu"\s*:\s*"' + expected_timing + rb'"', header):
        raise ValueError(f"Unexpected CUDA timing mode: {path}")


def verify_result(plan: dict, arm: str, phase: str, job: str) -> dict:
    case = ROOT / arm
    wanted = set(plan["clip_order"])
    if phase == "standard":
        (progress,) = (case / "progress").glob("*/progress.json")
        data = read(progress)
        targets = {row["record"]["clip_id"]: row for row in data["targets"]}
        if (
            set(targets) != wanted
            or set(data["clips"]) != wanted
            or any(row["status"] != "generated" for row in data["clips"].values())
        ):
            raise ValueError(
                f"Expected a new standard publication for every fixed clip: {progress}"
            )
        for clip, row in targets.items():
            anchor = plan["inputs"]["clips"][clip]
            if any(
                row[field] != anchor[field]
                for field in ("record", "media_sha256", "manifest_sha256")
            ):
                raise ValueError(f"Standard CLI bound different input for {clip}")
        recording = progress.with_name("recording.json")
    elif phase == "multiview-prefix":
        progress = case / "prefix/prefix-progress.json"
        data = read(progress)
        if set(data) != wanted or any(
            set(row) != {"fixed_ball_input", "multiview_pose", "multiview_tracking"}
            for row in data.values()
        ):
            raise ValueError(f"Incomplete candidate or tracking generation: {progress}")
        recording = case / "prefix-recording.json"
    else:
        is_run = phase == "multiview-run"
        progress = case / "multiview" / ("run.json" if is_run else "prepare.json")
        data = read(progress)
        if data["errors"] or set(data["clips"]) != wanted:
            raise ValueError(f"Incomplete multiview reconstruction: {progress}")
        if is_run and any(
            not read(case / "multiview" / clip / "scene.json")["exports"].get("scene")
            for clip in wanted
        ):
            raise ValueError(f"Expected all seven new multiview exports: {progress}")
        recording = case / (
            f"multiview/recording-{job}.json" if is_run else "prepare-recording.json"
        )
    recorder_complete(recording, gpu=phase in {"standard", "multiview-run"})
    return {
        "recording": str(recording),
        "progress": str(progress),
        "progress_sha256": digest(progress),
    }


def measure(plan: dict, arm: str, phase: str, prepared: dict, job: str) -> dict:
    folder = ROOT / arm / "timings" / phase
    folder.mkdir(parents=True)
    command, environment = invocation(plan, arm, phase, prepared)
    cwd = Path(prepared["cwd"])
    receipt = {
        "phase": phase,
        "arm": arm,
        "head": prepared["head"],
        "cwd": str(cwd),
        "command": command,
        "environment": environment,
        "start_utc": now(),
    }
    write(folder / "invocation.json", receipt)
    print(f"{arm} {phase} started", flush=True)
    started = perf_counter()
    with (folder / "cli.log").open("xb") as log:
        child = subprocess.run(
            ["/usr/bin/time", "-v", "-o", str(folder / "time.txt"), *command],
            cwd=cwd,
            env={**os.environ, **environment},
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    receipt.update(
        {
            "exit_code": child.returncode,
            "wall_seconds": perf_counter() - started,
            "finish_utc": now(),
        }
    )
    try:
        receipt.update(verify_result(plan, arm, phase, job))
    except (ValueError, OSError, KeyError) as error:
        receipt["verification_error"] = str(error)
    write(folder / "result.json", receipt)
    print(
        f"{arm} {phase} completed in {receipt['wall_seconds']:.2f}s, exit {child.returncode}",
        flush=True,
    )
    return receipt


def measure_preflight(arm: str, prepared: dict) -> dict:
    folder = ROOT / arm / "timings" / "input-preflight"
    folder.mkdir(parents=True)
    proof = folder / "result.json"
    command = [
        prepared["command"][0],
        "-B",
        str(ROOT / "preflight.py"),
        arm,
        "--receipt",
        str(proof),
        "--verify-standard",
    ]
    print(f"{arm} CPU input preflight started", flush=True)
    started = perf_counter()
    with (folder / "cli.log").open("xb") as log:
        process = subprocess.run(
            command,
            cwd=prepared["cwd"],
            env={
                **os.environ,
                **prepared["environment"],
                "PYTHONPATH": ".",
                "CUDA_VISIBLE_DEVICES": "",
            },
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    result = {
        "exit_code": process.returncode,
        "wall_seconds": perf_counter() - started,
        "log": str(folder / "cli.log"),
        "command": command,
    }
    if process.returncode == 0:
        evidence = read(proof)
        if (
            evidence["status"] != "passed"
            or not evidence["standard_checked"]
            or evidence["cuda_initialized"]
        ):
            raise ValueError(f"Incomplete CPU input preflight: {proof}")
        result["receipt"] = str(proof)
    else:
        print(
            (folder / "cli.log").read_text(encoding="utf-8")[-6000:],
            file=sys.stderr,
            flush=True,
        )
    print(
        f"{arm} CPU input preflight completed in {result['wall_seconds']:.2f}s, exit {process.returncode}",
        flush=True,
    )
    return result


def main() -> int:
    job = os.environ.get("TENNIS_RUN_ID")
    if os.environ.get("TENNIS_GPU_RESOURCE") != "all" or not job:
        raise RuntimeError("The fixed-seven pair requires an exclusive queue job")
    plan, invocations = runtime_inputs()
    plan["inputs"] = read(ROOT / "inputs.json")
    repro = Path(os.environ["TENNIS_REPRO_DIR"])
    (repro / "output_dir.txt").write_text(f"{ROOT}\n", encoding="utf-8")
    for name in (
        "e2e.py",
        "multiview.py",
        "preflight.py",
        "prepare.py",
        "launch.json",
        "inputs.json",
        "estimate.json",
    ):
        shutil.copy2(ROOT / name, repro / name)
    started = perf_counter()
    summary = {
        "job": job,
        "heads": plan["inputs"]["heads"],
        "start_utc": now(),
        "slot_target_seconds": SLOT_SECONDS,
        "completed_pairs": [],
        "status": "running",
    }
    write(ROOT / "execution.json", summary)

    stop = Event()
    state: dict = {}

    def sample() -> None:
        try:
            host_samples(ROOT / "host-samples.jsonl", stop, state, os.getpgrp())
        except (OSError, psutil.Error) as error:
            state["sampling_error"] = str(error)
            print(f"Host sampling failed: {error}", file=sys.stderr, flush=True)

    samples = Thread(target=sample)
    samples.start()
    try:
        summary["input_preflight"] = {}
        for arm in ARMS:
            state["stage"] = f"{arm}/input-preflight"
            summary["input_preflight"][arm] = evidence = measure_preflight(
                arm, invocations[arm]
            )
            write(ROOT / "execution.json", summary)
            if evidence["exit_code"]:
                summary.update(status="input_preflight_failed", failed_arm=arm)
                return 1
        runtime_inputs()
        for phase in PHASES:
            # Keep the multi-clip executor intact and only stop at a paired boundary.
            if summary["completed_pairs"] and perf_counter() - started >= SLOT_SECONDS:
                summary.update(
                    status="budget_reached_at_pair_boundary", pending_phase=phase
                )
                return 11
            results = {}
            for arm in ARMS:
                state["stage"] = f"{arm}/{phase}"
                try:
                    results[arm] = measure(plan, arm, phase, invocations[arm], job)
                except (ValueError, OSError, KeyError) as error:
                    results[arm] = {"verification_error": str(error)}
                    print(f"{arm} {phase} failed: {error}", file=sys.stderr, flush=True)
            summary["completed_pairs"].append({"phase": phase, "arms": results})
            write(ROOT / "execution.json", summary)
            if any(
                row.get("exit_code") != 0 or "verification_error" in row
                for row in results.values()
            ):
                summary.update(status="phase_failed", failed_phase=phase)
                return 1
        if "sampling_error" in state:
            summary["status"] = "host_sampling_failed"
            return 1
        summary["status"] = "complete"
        return 0
    finally:
        stop.set()
        samples.join()
        summary.update(
            finish_utc=now(), queue_command_wall_seconds=perf_counter() - started
        )
        if "sampling_error" in state:
            summary["host_sampling_error"] = state["sampling_error"]
        write(ROOT / "execution.json", summary)


if __name__ == "__main__":
    raise SystemExit(main())
