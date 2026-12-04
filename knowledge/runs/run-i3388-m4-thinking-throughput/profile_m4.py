"""Time-boxed, unscored M4 thinking throughput measurements on a single GPU."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import signal
import statistics
import struct
import subprocess
import sys
import time
from threading import Lock
from typing import NamedTuple
from unittest.mock import patch


HEAD = "47702d3ea4e618e195abc7dd2b4bbe1ffaf9b1f9"
MANIFEST_SHA = "e391727d1d10eab3e1bc6831b690a83ea9298c1bbeb589bf728b7ea30adf53db"
REFERENCE_SHA = "edad465068dddc03058b91e29ba05c2a3653de29f16ac55522be7df713afff00"
FULL_BUDGET = 16384
LOW_BUDGET = 8192
ENGINE_SEQS = 64
WALL_SECONDS = 4150
MTP_RESERVE = 1150


def json_line(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_rows(path):
    if not path.is_file():
        return []
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.endswith("\n")]


def p95(values):
    values = sorted(values)
    return values[math.ceil(0.95 * len(values)) - 1] if values else None


def describe(values):
    return {
        "n": len(values),
        "mean": statistics.mean(values) if values else None,
        "median": statistics.median(values) if values else None,
        "p95": p95(values),
        "max": max(values, default=None),
    }


def timed_scheduler(**kwargs):
    """Pick the stock async/sync scheduler and vary its token budget only."""
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler

    config = kwargs["vllm_config"].scheduler_config
    native = AsyncScheduler if config.async_scheduling else Scheduler

    class TimedScheduler(native):
        def __init__(self):
            super().__init__(**kwargs)
            with open(os.environ["EVENT_VLM_PROFILE_BUDGET"], "rb") as file:
                self.budget_page = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
            self.last_budget = None
            self.reserved = config.max_num_batched_tokens - self.max_num_scheduled_tokens
            self.encoder_budget = self.max_num_encoder_input_tokens

        def schedule(self, throttle_prefills=False):
            budget, = struct.unpack_from("<I", self.budget_page)
            if budget != self.last_budget:
                if not self.reserved < budget <= FULL_BUDGET:
                    raise ValueError(f"Invalid profiled vLLM token budget {budget}")
                self.max_num_scheduled_tokens = budget - self.reserved
                self.scheduler_config.max_num_batched_tokens = budget
                self.max_num_encoder_input_tokens = min(budget, self.encoder_budget)
                self.last_budget = budget
                print(f"profile_scheduler_budget={budget} scheduled_limit={self.max_num_scheduled_tokens}", flush=True)
            return super().schedule(throttle_prefills=throttle_prefills)

    return TimedScheduler()


def pool_and_settings(root):
    from src.tasks.event_vlm.evaluation.inference import Prompt, generation_settings
    from src.tasks.event_vlm.evaluation.runner import EvaluationInputs, validation_rows
    from src.tasks.event_vlm.sft.chat import prepare_chat
    from src.tasks.event_vlm.sft.release import Release

    val = root / "data/val"
    excluded_file = root / "preparation/m4-nonthinking-3484-matched-64.jsonl"
    if hashlib.sha256(excluded_file.read_bytes()).hexdigest() != REFERENCE_SHA:
        raise ValueError("The 64 reserved candidates differ")
    excluded = {item["candidate_id"] for item in read_rows(excluded_file)}
    release = Release.load(val / "event-vlm-sft-v1", val, MANIFEST_SHA)
    rows = validation_rows(release, "val", None)
    if len(rows) != 848 or len(excluded) != 64:
        raise ValueError("Unexpected val partition or excluded set")
    candidates = sorted(
        (row for row in rows if row.candidate.candidate_id not in excluded),
        key=lambda row: hashlib.sha256(("3388-m4-profile\0" + row.candidate.candidate_id).encode()).digest(),
    )
    if len(candidates) != 784:
        raise ValueError("Profiling candidates overlap the validated subset")

    inputs = EvaluationInputs()
    prompts = [
        Prompt(
            prepare_chat(
                row, "a1", for_training=False, show_upstream_kind=inputs.show_upstream_kind,
                settings=inputs.for_sport(row.sport),
            ),
            release.media_root(row, for_training=False),
        )
        for row in candidates
    ]
    settings = generation_settings(
        "M4", root / "cache/hf", max_new_tokens=65536, max_length=69632,
        enable_thinking=True, seed=0,
    )
    return prompts, settings


class Condition(NamedTuple):
    active: int
    budget: int
    mtp: bool
    warmup: int
    duration: int

    @property
    def name(self):
        return f"{self.active}seq-{self.budget}tokens-mtp{int(self.mtp)}"


class PhaseEnded(Exception):
    pass


class PhaseStats:
    def __init__(self, condition, output, deadline):
        self.condition = condition
        self.output = output
        self.start = time.monotonic() + condition.warmup
        self.end = min(self.start + condition.duration, deadline)
        self.last = self.start
        self.emit_at = self.start
        self.totals = Counter()
        self.frames = Counter()
        self.running = self.waiting = self.kv = 0.0
        self.samples = []
        self.lengths = []
        self.thinking_lengths = []
        self.frame_lock = Lock()

    def in_window(self, at):
        return self.start <= at <= self.end

    def record(self, *, scheduler_stats, iteration_stats, **_):
        if scheduler_stats is not None:
            self.running = scheduler_stats.num_running_reqs
            self.waiting = scheduler_stats.num_waiting_reqs
            self.kv = scheduler_stats.kv_cache_usage
        if not self.in_window(time.monotonic()):
            return
        if iteration_stats is not None:
            self.totals["generated"] += iteration_stats.num_generation_tokens
            self.totals["prefilled"] += iteration_stats.num_prompt_tokens
            self.totals["preemptions"] += iteration_stats.num_preempted_reqs
        if scheduler_stats is not None and scheduler_stats.spec_decoding_stats is not None:
            spec = scheduler_stats.spec_decoding_stats
            self.totals["draft"] += spec.num_draft_tokens
            self.totals["accepted_draft"] += spec.num_accepted_tokens

    def frame(self, decode, prompt):
        wall = time.monotonic()
        cpu = time.thread_time()
        result = decode(prompt)
        at = time.monotonic()
        if self.in_window(at):
            with self.frame_lock:
                self.frames["frames_wall"] += at - wall
                self.frames["frames_cpu"] += time.thread_time() - cpu
                self.frames["frame_requests"] += 1
        return result

    def step(self, delegate, active):
        before = time.monotonic()
        if before >= self.end:
            raise PhaseEnded
        outputs = delegate()
        at = time.monotonic()
        for output in outputs:
            if output.finished:
                active.discard(output.request_id)
        if self.in_window(at):
            self.last = at
            self.totals["step_seconds"] += at - max(before, self.start)
            self.totals["steps"] += 1
            if at >= self.emit_at:
                row = {
                    "monotonic": at, "running": self.running, "waiting": self.waiting,
                    "requests_in_frontend": len(active), "kv": self.kv, "totals": dict(self.totals),
                }
                self.output.write(json_line(row) + "\n")
                self.samples.append(row)
                self.emit_at = at + 1
        return outputs

    def collect(self, result):
        if self.in_window(time.monotonic()):
            self.lengths.append(result.completion.generated_tokens)
            if result.completion.thinking_tokens is not None:
                self.thinking_lengths.append(result.completion.thinking_tokens)
            self.totals["preparation_wait_seconds"] += result.prepare_seconds

    def summarize(self):
        elapsed = self.last - self.start
        if elapsed <= 0 or not self.samples:
            raise RuntimeError("No vLLM steps in the measurement window")
        totals = dict(self.totals)
        with self.frame_lock:
            totals.update(self.frames)
        totals.update(
            generated_per_second=totals.get("generated", 0) / elapsed,
            samples_per_second=len(self.lengths) / elapsed, completed=len(self.lengths),
        )
        return {
            **self.condition._asdict(), "name": self.condition.name, "pid": os.getpid(),
            "start": self.start, "end": self.last, "measured_seconds": elapsed,
            "running": describe([sample["running"] for sample in self.samples]),
            "waiting": describe([sample["waiting"] for sample in self.samples]),
            "kv_ratio": describe([sample["kv"] for sample in self.samples]),
            "generated_lengths_of_completions": describe(self.lengths),
            "thinking_lengths_of_completions": describe(self.thinking_lengths),
            **totals,
        }


def measure(backend, prompts, condition, budget_page, out, deadline):
    if deadline - time.monotonic() < condition.warmup + 110:
        raise TimeoutError("Insufficient budget for a steady measurement")
    engine = backend.model.llm_engine
    if not engine.reset_prefix_cache(reset_running_requests=True):
        raise RuntimeError("Could not reset the prefix cache between conditions")
    engine.reset_encoder_cache()
    struct.pack_into("<I", budget_page, 0, condition.budget)
    backend.concurrency = condition.active
    active = set()
    add_request = engine.add_request
    step = engine.step
    decode = backend._decode_video

    def admitted(request_id, *args, **kwargs):
        result = add_request(request_id, *args, **kwargs)
        active.add(request_id)
        return result

    with (out / (condition.name + ".jsonl")).open("w", encoding="utf-8", buffering=1) as file:
        stats = PhaseStats(condition, file, deadline)
        print(json_line({"phase_start": condition.name, "deadline": stats.end}), flush=True)
        try:
            with (
                patch.object(engine.logger_manager, "record", stats.record),
                patch.object(engine, "add_request", admitted),
                patch.object(engine, "step", lambda: stats.step(step, active)),
                patch.object(backend, "_decode_video", lambda prompt: stats.frame(decode, prompt)),
            ):
                for result in backend.generate(prompts):
                    stats.collect(result)
        except PhaseEnded:
            pass
        finally:
            if active:
                engine.abort_request(list(active))
        summary = stats.summarize()
        if summary["generated_per_second"] <= 0:
            raise RuntimeError(f"No generated tokens for {condition.name}")
        if bool(summary.get("draft", 0)) != condition.mtp:
            raise RuntimeError(f"Effective draft-token statistics disagree for {condition.name}")
        write_json(out / (condition.name + ".json"), summary)
        print(json_line({"phase_end": summary}), flush=True)
        return summary


def stable(phase):
    return (
        phase["measured_seconds"] >= 100
        and not phase.get("preemptions", 0)
        and phase["kv_ratio"]["p95"] < 0.96
        and phase["running"]["median"] >= 0.8 * phase["active"]
    )


def winner(phases):
    usable = [phase for phase in phases if stable(phase)]
    if not usable:
        raise RuntimeError("No steady condition without KV pressure")
    return max(usable, key=lambda phase: phase["generated_per_second"])


def engine_phases(root, out, deadline, mtp, active):
    import vllm
    from src.tasks.event_vlm.evaluation.inference import VllmBackend

    cache = root / "cache/hf"
    prompts, settings = pool_and_settings(root)
    page = out / f"scheduler-mtp{int(mtp)}.bin"
    page.write_bytes(struct.pack("<I", FULL_BUDGET))
    os.environ["EVENT_VLM_PROFILE_BUDGET"] = str(page)
    raw_llm = vllm.LLM
    started = time.monotonic()

    def instrumented_llm(**options):
        return raw_llm(**options, scheduler_cls="profile_m4.timed_scheduler", disable_log_stats=False)

    with patch.object(vllm, "LLM", instrumented_llm):
        backend = VllmBackend(
            "M4", cache, None, settings, concurrency=ENGINE_SEQS, views=2,
            max_num_batched_tokens=FULL_BUDGET, mtp_tokens=1 if mtp else None,
        )
    backend.decode_workers = min(8, max(1, backend.available_cpus - 2))
    engine = backend.model.llm_engine
    if engine.logger_manager is None:
        raise RuntimeError("vLLM iteration statistics are disabled")
    write_json(out / f"engine-mtp{int(mtp)}.json", {
        "load_seconds": time.monotonic() - started,
        "engine_pid": os.getpid(),
        "async_scheduling": engine.vllm_config.scheduler_config.async_scheduling,
        "kv_blocks": engine.vllm_config.cache_config.num_gpu_blocks,
        "runtime": backend.runtime, "generation": settings.model_dump(mode="json"),
        "candidate_count": len(prompts),
    })
    print(f"model_loaded_once mtp={int(mtp)} pid={os.getpid()}", flush=True)
    with page.open("r+b") as file, mmap.mmap(file.fileno(), 0) as budget_page:
        if mtp:
            for budget in (FULL_BUDGET, LOW_BUDGET):
                measure(backend, prompts, Condition(active, budget, True, 40, 215), budget_page, out, deadline)
            return

        phases = [
            measure(backend, prompts, Condition(count, FULL_BUDGET, False, 45, 290),
                    budget_page, out, deadline)
            for count in (8, 16, 32)
        ]
        high = phases[-1]
        extra = 48 if stable(high) and high["kv_ratio"]["p95"] * 1.5 < 1.02 else (
            40 if stable(high) and high["kv_ratio"]["p95"] < 0.87 else 24
        )
        phases.append(measure(backend, prompts, Condition(extra, FULL_BUDGET, False, 45, 290),
                              budget_page, out, deadline))
        high = phases[-1]
        if (
            extra == 48 and stable(high) and high["kv_ratio"]["p95"] * 64 / 48 < 0.97
            and high["generated_per_second"] >= 1.04 * phases[2]["generated_per_second"]
            and deadline - time.monotonic() >= 610
        ):
            phases.append(measure(backend, prompts, Condition(64, FULL_BUDGET, False, 45, 290),
                                  budget_page, out, deadline))
        active = winner(phases)["active"]
        write_json(out / "selected-concurrency.json", {"active": active})
        measure(backend, prompts, Condition(active, LOW_BUDGET, False, 40, 215),
                budget_page, out, deadline)


def cpu_constraints():
    limits = {}
    for key in ("cpu", "cpu,cpuacct", "cpuset", "unified"):
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            hierarchy, controllers, name = line.split(":", 2)
            if controllers == key or (key == "unified" and hierarchy == "0"):
                base = Path("/sys/fs/cgroup") / (controllers or ".")
                path = base / name.lstrip("/")
                for parent in (path, *path.parents):
                    if not parent.is_relative_to(base):
                        break
                    files = ("cpu.max", "cpu.stat", "cpu.cfs_quota_us", "cpu.cfs_period_us",
                             "cpuset.cpus", "cpuset.cpus.effective")
                    for file in files:
                        if (parent / file).is_file():
                            limits[str((parent / file).relative_to(base))] = (parent / file).read_text().strip()
    return {
        "affinity": sorted(os.sched_getaffinity(0)),
        "nproc": int(subprocess.check_output(["nproc"], text=True)),
        "taskset": subprocess.check_output(["taskset", "-p", str(os.getpid())], text=True).strip(),
        "cgroup_limits": limits,
    }


def run_child(command, timeout):
    with subprocess.Popen(command, start_new_session=True) as child:
        try:
            return child.wait(timeout=max(1, timeout))
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=12)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            return 124


def driver(root, out):
    script = str(Path(__file__).resolve())
    output = [str(out), str(root)]
    deadline = time.monotonic() + WALL_SECONDS
    write_json(out / "cpu-constraints.json", cpu_constraints())
    collectors = [
        subprocess.Popen([sys.executable, str(Path(script).with_name("profile_telemetry.py")),
                          kind, str(os.getpid()), str(out / f"{kind}-telemetry.jsonl")])
        for kind in ("gpu", "cpu")
    ]
    statuses = {}
    try:
        base_deadline = deadline - MTP_RESERVE
        statuses["base"] = run_child(
            [sys.executable, script, "base", *output, "--deadline", str(base_deadline)],
            base_deadline - time.monotonic() + 18,
        )
        selected = out / "selected-concurrency.json"
        if selected.is_file() and deadline - time.monotonic() > 350:
            active = json.loads(selected.read_text())["active"]
            statuses["mtp"] = run_child(
                [sys.executable, script, "mtp", *output, "--active", str(active),
                 "--deadline", str(deadline - 20)],
                deadline - time.monotonic(),
            )
        else:
            statuses["mtp"] = "missing viable concurrency or remaining time"
    finally:
        for child in collectors:
            child.terminate()
        for child in collectors:
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
    write_json(out / "stages.json", statuses)
    print(json_line({"stage_exit_codes": statuses}), flush=True)
    if statuses != {"base": 0, "mtp": 0}:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("driver", "base", "mtp"))
    parser.add_argument("output", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--active", type=int, default=8)
    parser.add_argument("--deadline", type=float)
    args = parser.parse_args()
    if args.mode == "driver":
        driver(args.root, args.output)
    else:
        engine_phases(args.root, args.output, args.deadline, args.mode == "mtp", args.active)


if __name__ == "__main__":
    main()
