"""Run the stride-1 control and temporal timings consecutively in one exclusive queue job."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import partial
from itertools import pairwise
from math import isfinite
from pathlib import Path
from statistics import median, quantiles
from threading import Event, Thread
from time import monotonic
from typing import Any

from codino_speed import (
    CODINO_CODE_SHA256,
    CODINO_SPEED_COMMIT,
    pinned_source,
    upstream_pythonpath,
    verify_ops,
)
from codino_speed import CONDITIONS as CODINO_CONTROLS
from protocol import EVALUATION_BOXES, EVALUATION_IMAGES, EVALUATION_SHA256, RUN_DIR
from speed import expected_ids

from src.tennis_scene.evaluation.player_pose.bundle import pinned_file
from src.utils.checksum import dual_sha256
from src.utils.inference_benchmark_inputs import timed_batch_sha256
from src.utils.io import write_json_atomic

SCHEMA = "meiji_paired_detector_speed_suite_v1"
QUIET_SCHEMA = "meiji_paired_detector_speed_suite_v2"
SAMPLE_INTERVAL_SEC = 2.0
EXTERNAL_CPU_CORE_LIMIT = 1.0
QUIET_CORES = 2.0
QUIET_WINDOW_SEC = 30
QUIET_START_SEC = 30 * 60
QUIET_CASE_SEC = 5 * 60
QUIET_TOTAL_SEC = 45 * 60
MEMOTR_TRT = "memotr-trt16-stride1"
CONDITION_ORDER = (
    "dino-swin-l/pt16",
    "taq-pt16-stride1",
    "rfdetr-l/trt16",
    "ecdet-l-o365/pt16",
    "codino-swin-l/pt16",
    "taq-trt16-stride1",
    "rtdetrv4-l/pt16",
    "dino-swin-l/trt16",
    "memotr-pt16-stride1",
    "rfdetr-l/pt16",
    "ecdet-x-o365/pt16",
    "memotr-trt16-stride1",
    "rtdetrv4-x/pt16",
    "codino-vit-l/pt16",
)
OPTIONAL_TRT = ("taq-trt16-stride1", "memotr-trt16-stride1")


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True)
class ProcessTime:
    pid: int
    parent: int
    start: int
    ticks: int
    command: str


def _process_times() -> dict[int, ProcessTime]:
    result = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            stat = (entry / "stat").read_text(errors="replace")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        head, tail = stat.rsplit(")", 1)
        fields = tail.split()
        pid = int(entry.name)
        result[pid] = ProcessTime(
            pid,
            int(fields[1]),
            int(fields[19]),
            int(fields[11]) + int(fields[12]),
            head.partition("(")[2],
        )
    return result


def external_cpu(
    previous: Mapping[int, ProcessTime],
    current: Mapping[int, ProcessTime],
    *,
    observer_pid: int,
    seconds: float,
    ticks_per_sec: int,
) -> dict[str, Any]:
    ancestry = {pid: row.parent for pid, row in current.items()}
    internal = {observer_pid}
    while children := {
        pid
        for pid, parent in ancestry.items()
        if parent in internal and pid not in internal
    }:
        internal.update(children)
    processes = []
    for pid, now in current.items():
        prior = previous.get(pid)
        if pid in internal or prior is None or now.start != prior.start:
            continue
        used = (now.ticks - prior.ticks) / (ticks_per_sec * seconds)
        if used > 0:
            processes.append({"pid": pid, "command": now.command, "cpu_cores": used})
    return {
        "seconds": seconds,
        "external_cpu_cores": sum(row["cpu_cores"] for row in processes),
        "external_top": sorted(processes, key=lambda row: -row["cpu_cores"])[:10],
    }


def _cpu_intervals(
    stop: Event, limit_seconds: float | None = None
) -> Iterator[dict[str, Any]]:
    ticks = os.sysconf("SC_CLK_TCK")
    since, previous = monotonic(), _process_times()
    deadline = None if limit_seconds is None else since + limit_seconds
    while deadline is None or (remaining := deadline - monotonic()) > 0:
        delay = (
            SAMPLE_INTERVAL_SEC
            if deadline is None
            else min(SAMPLE_INTERVAL_SEC, remaining)
        )
        if stop.wait(delay):
            return
        now, current = monotonic(), _process_times()
        yield {
            "at_utc": _utc_now(),
            **external_cpu(
                previous,
                current,
                observer_pid=os.getpid(),
                seconds=now - since,
                ticks_per_sec=ticks,
            ),
        }
        since, previous = now, current


def _sample_cpu(stop: Event, samples: list[dict[str, Any]]) -> None:
    try:
        samples.extend(_cpu_intervals(stop))
    except (OSError, ValueError, IndexError) as error:
        samples.append({"at_utc": _utc_now(), "error": str(error)})


def _load_distribution(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    values = [row["external_cpu_cores"] for row in samples]
    return {
        "samples": len(values),
        "median_external_cores": median(values) if values else None,
        "p95_external_cores": (
            quantiles(values, n=100, method="inclusive")[94]
            if len(values) > 1
            else (values[0] if values else None)
        ),
    }


def wait_for_quiet(limit_seconds: float) -> dict[str, Any]:
    """Wait for a rolling 30-second window under the agreed CPU ceiling."""
    if limit_seconds < QUIET_WINDOW_SEC:
        return {
            "status": "budget_exhausted",
            "limit_seconds": limit_seconds,
            "wait_seconds": 0.0,
            **_load_distribution(()),
        }
    window = deque(maxlen=int(QUIET_WINDOW_SEC / SAMPLE_INTERVAL_SEC))
    started = monotonic()
    outcome = "timed_out"
    try:
        for sample in _cpu_intervals(Event(), limit_seconds):
            window.append(sample)
            if (
                len(window) == window.maxlen
                and sum(row["seconds"] for row in window) >= QUIET_WINDOW_SEC
                and median(row["external_cpu_cores"] for row in window) <= QUIET_CORES
            ):
                outcome = "quiet"
                break
    except (OSError, ValueError, IndexError) as error:
        outcome = f"unobserved: {error}"
    return {
        "status": outcome,
        "limit_seconds": limit_seconds,
        "wait_seconds": min(monotonic() - started, limit_seconds),
        **_load_distribution(tuple(window)),
    }


def _gpu_processes() -> dict[str, Any]:
    try:
        query = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return {"available": False, "processes": [], "error": str(error)}
    lines = query.stdout.strip().splitlines()
    if any(not line.partition(",")[0].strip().isdigit() for line in lines):
        return {"available": False, "processes": [], "query_output": lines}
    return {"available": True, "processes": lines}


def _snapshot() -> dict[str, Any]:
    processes = subprocess.run(
        ["ps", "-eo", "pid,ppid,pcpu,comm", "--sort=-pcpu"],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    ).stdout.splitlines()
    return {
        "at_utc": _utc_now(),
        "loadavg": os.getloadavg(),
        "available_cpus": len(os.sched_getaffinity(0)),
        "top_processes_by_cpu_since_start": processes[:13],
        "gpu_compute_processes": _gpu_processes(),
    }


def assess_load(
    samples: Sequence[Mapping[str, Any]],
    before: Mapping[str, Any],
    after: Mapping[str, Any],
) -> dict[str, Any]:
    gpu = (before["gpu_compute_processes"], after["gpu_compute_processes"])
    other = [
        row.get("external_cpu_cores", 0.0) >= EXTERNAL_CPU_CORE_LIMIT for row in samples
    ]
    reasons = []
    if any(a and b for a, b in pairwise(other)):
        reasons.append("external_cpu_sustained")
    if any(row["processes"] for row in gpu):
        reasons.append("external_gpu_compute_process")
    if reasons:
        return {"status": "contended", "reasons": reasons}
    if len(samples) < 2 or any("error" in row for row in samples):
        reasons.append("cpu_load_unobserved")
    if not all(row["available"] for row in gpu):
        reasons.append("gpu_process_list_unavailable")
    return {"status": "unobserved" if reasons else "clean", "reasons": reasons}


def assess_steady_load(
    samples: Sequence[Mapping[str, Any]],
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    short: Mapping[str, Any],
) -> dict[str, Any]:
    """Use CPU interval midpoints inside the three measured post-warmup windows."""
    windows = []
    sample_index = 0
    for block in short["windows"]:
        start = datetime.fromisoformat(block["started_at_utc"])
        offsets = block["step_start_offsets_ms"]
        sample_index += len(offsets)
        last = short["samples"][sample_index - 1]
        windows.append(
            (
                start
                + timedelta(milliseconds=offsets[block["window"]["warmup_frames"]]),
                start + timedelta(milliseconds=offsets[-1] + last["wall_ms"]),
            )
        )
    measured = []
    for row in samples:
        if "error" not in row:
            at = datetime.fromisoformat(row["at_utc"]) - timedelta(
                seconds=row["seconds"] / 2
            )
            if any(start <= at < end for start, end in windows):
                measured.append(row)
    distribution = _load_distribution(measured)
    legacy = assess_load(samples, before, after)
    reasons = []
    if len(measured) < 2 or any("error" in row for row in samples):
        reasons.append("cpu_load_unobserved")
    elif distribution["median_external_cores"] > QUIET_CORES:
        reasons.append("external_cpu_median_above_limit")
    if "external_gpu_compute_process" in legacy["reasons"]:
        reasons.append("external_gpu_compute_process")
    return {
        "status": "unobserved"
        if "cpu_load_unobserved" in reasons
        else "contended"
        if reasons
        else "clean",
        "reasons": reasons,
        **distribution,
        "legacy": legacy,
    }


def steady_metrics(
    receipt: Mapping[str, Any], condition: str, plan: Mapping[str, Any]
) -> dict[str, Any]:
    schema = (
        "meiji_contiguous_control_speed_v1"
        if "/" in condition
        else "meiji_temporal_detection_speed_v1"
    )
    if (
        receipt["schema"] != schema
        or receipt["condition"] != condition
        or receipt["manifest_sha256"] != plan["manifest_sha256"]
        or receipt["environment"]["execution_head"] != plan["execution_head"]
        or receipt["environment"]["execution_tracked_changes"]
    ):
        raise ValueError(f"Speed receipt differs from the pinned plan for {condition}")
    if condition in CODINO_CONTROLS:
        source = plan["codino"]
        assets = receipt["assets"]
        if (
            assets["adapter_commit"] != source["commit"]
            or assets["adapter_sha256"] != source["sha256"]
            or assets["batch_size"] != 1
        ):
            raise ValueError(
                f"Co-DINO receipt differs from the pinned adapter for {condition}"
            )
    steady = receipt["short"]["steady"]
    statistics = steady["summary"]["stage_wall"]
    if (
        steady["ordered_ids_sha256"] != plan["steady_ids_sha256"]
        or len(receipt["short"]["samples"]) != 390
        or statistics["samples"] != 300
        or statistics["items"] != 300
    ):
        raise ValueError(
            f"Speed receipt lacks the fixed steady samples for {condition}"
        )
    return statistics


def model_gpu_metrics(short: Mapping[str, Any]) -> dict[str, Any]:
    """Require CUDA events on every measured forward, including memory calls."""
    stats = short["steady"]["summary"]["model_gpu"]
    steady_samples = _steady_samples(short)
    for sample in steady_samples:
        forwards = [
            row["gpu_ms"] for row in sample["stages"] if row["stage"] == "forward"
        ]
        if not forwards or any(
            ms is None or not isfinite(ms) or ms <= 0 for ms in forwards
        ):
            raise ValueError("Missing or invalid CUDA event timing")
    if len(steady_samples) != 300 or stats["samples"] != 300 or stats["items"] != 300:
        raise ValueError("CUDA event timings must cover all 300 steady frames")
    return stats


def _steady_samples(short: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    result = []
    first = 0
    for block in short["windows"]:
        count = block["processed_frames"]
        result.extend(
            short["samples"][first + block["window"]["warmup_frames"] : first + count]
        )
        first += count
    if first != len(short["samples"]):
        raise ValueError("Speed window samples do not cover the recorded measurements")
    return result


def _command(
    condition: str, plan: Mapping[str, Any], attempt: Path
) -> tuple[list[str], Path]:
    base = ["--cohort", plan["cohort"], "--source", plan["source"]]
    if condition in CODINO_CONTROLS:
        receipt = attempt / "paired-speed.json"
        return [
            plan["control_python"],
            "-B",
            "-u",
            str(RUN_DIR / "codino_speed.py"),
            *base,
            "--model",
            condition.removesuffix("/pt16"),
            "--codino-assets",
            plan["codino"]["assets"],
            "--manifest",
            plan["manifest"],
            "--plan-sha256",
            plan["manifest_sha256"],
            "--output",
            str(receipt),
        ], receipt
    if "/" in condition:
        model, backend = condition.split("/")
        return [
            plan["control_python"],
            "-B",
            "-u",
            str(RUN_DIR / "speed.py"),
            *base,
            "--artifacts",
            plan["artifacts"],
            "--output",
            str(attempt),
            "case",
            "--model",
            model,
            "--backend",
            backend,
            "--paired-short",
            "--manifest",
            plan["manifest"],
            "--plan-sha256",
            plan["manifest_sha256"],
        ], attempt / model / backend / "paired-speed.json"
    command = [
        plan["temporal_python"],
        "-B",
        "-u",
        str(RUN_DIR / "temporal_speed.py"),
        *base,
        "--assets",
        plan["assets"],
        "--output",
        str(attempt / "timing"),
        "--manifest",
        plan["manifest"],
        "--condition",
        condition,
    ]
    if trt := plan["trt16"].get(condition):
        command += ["--graphs", trt["graphs"], "--parity", trt["parity"]]
    return command, attempt / "timing" / "speed.json"


def _case_environment(condition: str, plan: Mapping[str, Any]) -> dict[str, str]:
    environment = {
        **os.environ,
        "PYTHONPATH": f"{Path.cwd()}:{RUN_DIR}",
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "HF_HUB_OFFLINE": "1",
    }
    if condition in CODINO_CONTROLS:
        environment.update(
            PYTHONPATH=upstream_pythonpath(Path(plan["codino"]["assets"])),
            MKL_NUM_THREADS="4",
            OPENBLAS_NUM_THREADS="1",
        )
    return environment


def _run_attempt(
    root: Path, condition: str, job_id: str, plan: Mapping[str, Any]
) -> dict[str, Any]:
    folder = root / condition
    folder.mkdir(exist_ok=True, parents=True)
    attempt = folder / f"attempt-{len(list(folder.glob('attempt-*'))) + 1:03}"
    attempt.mkdir()
    command, receipt = _command(condition, plan, attempt)
    samples: list[dict[str, Any]] = []
    log = attempt / "command.log"
    before = _snapshot()
    start_error = None
    try:
        with (
            log.open("xb") as handle,
            subprocess.Popen(
                command,
                stdout=handle,
                stderr=subprocess.STDOUT,
                env=_case_environment(condition, plan),
            ) as process,
        ):
            stop = Event()
            sampler = Thread(target=_sample_cpu, args=(stop, samples), daemon=True)
            sampler.start()
            try:
                code = process.wait()
            finally:
                stop.set()
                sampler.join()
    except OSError as error:
        code = None
        start_error = str(error)
    after = _snapshot()
    info = {
        "job_id": job_id,
        "condition": condition,
        "exit_code": code,
        "start_error": start_error,
        "attempt": str(attempt.relative_to(root)),
        "log": str(log.relative_to(root)),
        "load": assess_load(samples, before, after),
    }
    if code == 0:
        try:
            measured = json.loads(receipt.read_bytes())
            stats = steady_metrics(measured, condition, plan)
            if "quiet_repeat" in plan:
                short = measured["short"]
                info.update(
                    load=assess_steady_load(samples, before, after, short),
                    model_gpu=model_gpu_metrics(short),
                )
            info.update(
                status="ok",
                stage_wall=stats,
                receipt={
                    "path": str(receipt.relative_to(root)),
                    "sha256": dual_sha256(receipt),
                },
            )
        except (OSError, ValueError, KeyError) as error:
            info.update(status="failed", receipt_error=str(error))
    else:
        info["status"] = "failed"
    write_json_atomic(
        attempt / "attempt.json",
        {
            **info,
            "before": before,
            "after": after,
            "cpu_samples": samples,
        },
    )
    print(
        f"{condition} {info['status']} {info['load']['status']} {info['attempt']}",
        flush=True,
    )
    return info


def select_attempt(run: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    first = run()
    if first["status"] != "ok" or first["load"]["status"] != "contended":
        return first
    retry = run()
    if retry["status"] == "ok":
        return {**retry, "replaces_attempt": first["attempt"]}
    return {**first, "failed_load_retry": retry["attempt"]}


def _plan(args: argparse.Namespace) -> dict[str, Any]:
    manifest = json.loads(args.manifest.read_bytes())
    steady = expected_ids(
        [
            {**block, "start": block["start"] + block["warmup_frames"]}
            for block in manifest["blocks"]
        ]
    )
    if len(steady) != 300 or manifest["measured_before_warmup_filter"] != 390:
        raise ValueError("The paired suite requires the fixed 390-frame plan")
    codino = None
    if args.codino_assets is not None:
        root = args.codino_assets.resolve(strict=True)
        pinned_source()
        verify_ops(root)
        codino = {
            "assets": str(root),
            "commit": CODINO_SPEED_COMMIT,
            "sha256": CODINO_CODE_SHA256,
        }
        if args.codino_inventory is not None:
            inventory = args.codino_inventory.resolve(strict=True)
            codino["assets_inventory"] = {
                "path": str(inventory),
                "sha256": dual_sha256(inventory),
                "files": len(inventory.read_bytes().splitlines()),
            }
    trt = {}
    for name, directory, receipt in args.trt16:
        if name not in OPTIONAL_TRT or name in trt:
            raise ValueError(f"Unexpected optional TRT16 condition {name}")
        graphs, parity = (
            Path(directory).resolve(strict=True),
            Path(receipt).resolve(strict=True),
        )
        if json.loads(parity.read_bytes())["passed"] is not True:
            raise ValueError(f"TRT16 parity must pass before measuring {name}")
        trt[name] = {
            "graphs": str(graphs),
            "parity": str(parity),
            "parity_sha256": dual_sha256(parity),
            "export_sha256": dual_sha256(graphs / "export-receipt.json"),
        }
    plan = {
        "execution_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        **{
            name: str(getattr(args, name).resolve())
            for name in (
                "cohort",
                "source",
                "artifacts",
                "assets",
                "manifest",
            )
        },
        "control_python": sys.executable,
        "temporal_python": str(args.temporal_python.absolute()),
        "manifest_sha256": dual_sha256(args.manifest),
        "steady_ids_sha256": timed_batch_sha256(steady, len(steady)),
        "conditions": [
            name
            for name in CONDITION_ORDER
            if (name not in OPTIONAL_TRT or name in trt)
            and (name not in CODINO_CONTROLS or codino is not None)
        ],
        "codino": codino,
        "trt16": trt,
        "load_policy": {
            "sample_interval_sec": SAMPLE_INTERVAL_SEC,
            "external_cpu_core_limit": EXTERNAL_CPU_CORE_LIMIT,
            "consecutive_intervals": 2,
            "load_retries_per_condition": 1,
        },
    }
    if args.quiet_repeat is not None:
        accuracy, prerequisite_job = args.quiet_repeat
        if (
            set(trt) != {MEMOTR_TRT}
            or codino is None
            or "assets_inventory" not in codino
            or Path(prerequisite_job).name != prerequisite_job
            or not prerequisite_job.endswith(".job")
        ):
            raise ValueError(
                "The repeat requires the MeMOTR TRT16 gate and copied Co-DINO inventory"
            )
        plan["quiet_repeat"] = {
            "accuracy_directory": str(Path(accuracy).resolve()),
            "accuracy_job": prerequisite_job,
            "order": ["forward", "reverse"],
        }
        plan["load_policy"].update(
            load_retries_per_condition=0,
            quiet_window_seconds=QUIET_WINDOW_SEC,
            job_start_wait_limit_seconds=QUIET_START_SEC,
            pass_condition_wait_limit_seconds=QUIET_CASE_SEC,
            total_wait_limit_seconds=QUIET_TOTAL_SEC,
            steady_external_cpu_median_max=QUIET_CORES,
        )
    return plan


def completed_accuracy(plan: Mapping[str, Any], queue: Path) -> dict[str, Any]:
    prerequisite = plan["quiet_repeat"]
    job = prerequisite["accuracy_job"]
    if not (queue / "done" / job).is_file():
        raise ValueError(
            f"MeMOTR TRT16 accuracy job must complete before timing: {job}"
        )
    capture = queue / "repro" / job.removesuffix(".job")
    output = Path(prerequisite["accuracy_directory"])
    sequence_path, score_path = (
        output / "sequence/receipt.json",
        output / "accuracy.json",
    )
    sequence = json.loads(sequence_path.read_bytes())
    score = json.loads(score_path.read_bytes())
    provenance = sequence["provenance"]
    sequence_sha = dual_sha256(sequence_path)
    input_plan = sequence["input"]
    scoring = score["scoring_execution"]
    if (
        not Path((capture / "output_dir.txt").read_text().strip()).samefile(output)
        or json.loads((capture / "run.json").read_bytes())["commit"]
        != plan["execution_head"]
        or sequence["backend"] != "trt16"
        or sequence["settings"]["condition"] != MEMOTR_TRT
        or score["condition"] != MEMOTR_TRT
        or score["scoring_images"] != EVALUATION_IMAGES
        or score["diagnostics"]["raw"]["official"]["spatial"]["overall"]["detection"][
            "references"
        ]
        != EVALUATION_BOXES
        or score["sequence_receipt_sha256"] != sequence_sha
        or score["evaluation"] != input_plan["evaluation"]
        or input_plan["evaluation"]["manifest_sha256"] != EVALUATION_SHA256
        or input_plan["images"] != 13656
        or input_plan["nominal_stride"] != 1
        or len(sequence["series"]) != 24
        or provenance["parity_receipt_sha256"]
        != plan["trt16"][MEMOTR_TRT]["parity_sha256"]
        or any(
            row["execution_head"] != plan["execution_head"]
            or row["execution_tracked_changes"]
            for row in (provenance, scoring)
        )
    ):
        raise ValueError(f"Inconsistent MeMOTR TRT16 accuracy evidence from {job}")
    return {
        "job_id": job,
        "sequence_receipt_sha256": sequence_sha,
        "accuracy_sha256": dual_sha256(score_path),
        "engine_plan_sha256": provenance["engine_plan_sha256"],
    }


def run_reverse_suite(
    root: Path, job_id: str, plan: dict[str, Any], prerequisite: Mapping[str, Any]
) -> bool:
    root.mkdir(parents=True, exist_ok=False)
    write_json_atomic(root / "plan.json", plan)
    total_wait = 0.0

    def preflight(limit: int) -> dict[str, Any]:
        nonlocal total_wait
        result = wait_for_quiet(min(limit, max(0.0, QUIET_TOTAL_SEC - total_wait)))
        total_wait += result["wait_seconds"]
        print(f"CPU preflight {result}", flush=True)
        return result

    rounds = []
    report = {
        "schema": QUIET_SCHEMA,
        "plan": plan,
        "job_id": job_id,
        "prerequisite": dict(prerequisite),
        "initial_cpu_wait": preflight(QUIET_START_SEC),
        "rounds": rounds,
    }
    write_json_atomic(root / "suite.json", report)
    order = plan["conditions"]
    for index, ordered in enumerate((order, reversed(order)), 1):
        trial: dict[str, Any] = {"round": index, "conditions": []}
        rounds.append(trial)
        for condition in ordered:
            wait = preflight(QUIET_CASE_SEC)
            result = _run_attempt(root, condition, job_id, plan)
            trial["conditions"].append({**result, "preflight": wait})
            report["total_wait_seconds"] = total_wait
            write_json_atomic(root / "suite.json", report)
    return all(row["status"] == "ok" for trial in rounds for row in trial["conditions"])


def run_suite(root: Path, job_id: str, plan: dict[str, Any]) -> bool:
    root.mkdir(parents=True, exist_ok=True)
    plan_path = root / "plan.json"
    if plan_path.is_file():
        if json.loads(plan_path.read_bytes()) != plan:
            raise ValueError(
                "Resume requires the original code, input and condition plan"
            )
    else:
        write_json_atomic(plan_path, plan)
    outcomes = {}
    for condition in plan["conditions"]:
        path = root / condition / "selected.json"
        previous = json.loads(path.read_bytes()) if path.is_file() else None
        if previous is not None and previous["status"] == "ok":
            receipt = pinned_file(root, previous["receipt"])
            stats = steady_metrics(json.loads(receipt.read_bytes()), condition, plan)
            if stats != previous["stage_wall"] or previous["condition"] != condition:
                raise ValueError(f"Resume found an altered selection for {condition}")
            selected = previous
        else:
            selected = select_attempt(
                partial(_run_attempt, root, condition, job_id, plan)
            )
            write_json_atomic(path, selected)
        outcomes[condition] = selected
        write_json_atomic(
            root / "suite.json",
            {
                "schema": SCHEMA,
                "plan": plan,
                "last_job_id": job_id,
                "conditions": outcomes,
            },
        )
    return all(row["status"] == "ok" for row in outcomes.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "cohort",
        "source",
        "artifacts",
        "assets",
        "manifest",
        "output",
        "temporal-python",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--trt16",
        action="append",
        default=[],
        nargs=3,
        metavar=("CONDITION", "GRAPHS", "PARITY"),
    )
    parser.add_argument("--codino-assets", type=Path)
    parser.add_argument("--codino-inventory", type=Path)
    parser.add_argument(
        "--quiet-repeat", nargs=2, metavar=("ACCURACY_DIR", "ACCURACY_JOB")
    )
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    plan = _plan(args)
    if args.plan_only:
        print(json.dumps(plan, indent=2))
        return
    job_id = os.environ.get("TENNIS_RUN_ID")
    capture_path = os.environ.get("TENNIS_REPRO_DIR")
    if not job_id or not capture_path or os.environ.get("TENNIS_GPU_RESOURCE") != "all":
        raise RuntimeError(
            "Run this payload through the shared queue with --resource all"
        )
    capture = Path(capture_path)
    reproduction = json.loads((capture / "run.json").read_bytes())
    if (
        reproduction["run_id"] != job_id
        or reproduction["resource"] != "all"
        or reproduction["logical_gpu_slot"] != "all"
        or reproduction["commit"] != plan["execution_head"]
    ):
        raise RuntimeError(
            "The exclusive queue reservation and checked-out HEAD must match the capture"
        )
    if subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"]
    ):
        raise RuntimeError("The paired speed run requires a clean tracked checkout")
    output = args.output.resolve()
    (capture / "output_dir.txt").write_text(str(output) + "\n", encoding="utf-8")
    if "quiet_repeat" in plan:
        prerequisite = completed_accuracy(plan, capture.resolve().parents[1])
        ok = run_reverse_suite(output, job_id, plan, prerequisite)
    else:
        ok = run_suite(output, job_id, plan)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
