"""Join profiling-condition windows to independently sampled device and CPU data."""

import json
from pathlib import Path
import sys

from profile_m4 import describe, p95, read_rows, stable, write_json


def in_window(rows, condition):
    return [row for row in rows if condition["start"] <= row["monotonic"] <= condition["end"]]


def window_rates(scheduler):
    if not scheduler:
        return []
    blocks = []
    base = scheduler[0]
    for row in scheduler[1:]:
        elapsed = row["monotonic"] - base["monotonic"]
        if elapsed >= 30:
            delta = row["totals"].get("generated", 0) - base["totals"].get("generated", 0)
            blocks.append(delta / elapsed)
            base = row
    return blocks


def role(process, frontend_pid):
    if process["pid"] == frontend_pid:
        return "frontend"
    name = process["name"].lower()
    if "enginecor" in name:
        return "engine_core"
    if "worker" in name and "vllm" in name:
        return "worker"
    return None


def cpu_summary(cpu, condition):
    result = {}
    for name in ("frontend", "engine_core", "worker"):
        groups = [
            [proc for proc in record.get("processes", []) if role(proc, condition["pid"]) == name]
            for record in cpu
        ]
        groups = [group for group in groups if group]
        result[name] = {
            "cores": describe([sum(p["cpu_cores"] for p in group) for group in groups]),
            "peak_thread_cores_p95": p95([max(p["peak_thread_cores"] for p in group) for group in groups]),
        }
    result["frame_decode_thread_mean_cores"] = condition.get("frames_cpu", 0) / condition["measured_seconds"]
    return result


def main():
    out = Path(sys.argv[1])
    gpu = read_rows(out / "gpu-telemetry.jsonl")
    cpu = read_rows(out / "cpu-telemetry.jsonl")
    report = []
    for path in sorted(out.glob("*seq-*tokens-mtp*.json")):
        phase = json.loads(path.read_text())
        local_gpu = in_window(gpu, phase)
        scheduler = read_rows(path.with_suffix(".jsonl"))
        row = dict(
            phase,
            steady=stable(phase),
            wall_token_rates_30s=describe(window_rates(scheduler)),
            gpu={key: describe([r[key] for r in local_gpu if key in r])
                 for key in ("gpu_busy_pct", "memory_access_active_pct", "power_w", "vram_mib")},
            gpu_sample_errors=sum("error" in r for r in local_gpu),
            cpu=cpu_summary(in_window(cpu, phase), phase),
        )
        report.append(row)
    valid = [row for row in report if row["steady"]]
    best = max(valid, key=lambda row: row["generated_per_second"]) if valid else None
    full = None
    if best:
        engine = json.loads((out / f"engine-mtp{int(best['mtp'])}.json").read_text())
        full = engine["load_seconds"] + (420468 / 64 * 848) / best["generated_per_second"]
    summary = {
        "conditions": report,
        "highest_observed_throughput": best["name"] if best else None,
        "val_seconds_at_3501_mean_generation_length": full,
        "gpu_monitor_events": [dict(r) for r in gpu if "error" in r or "gpm_supported" in r][:25],
        "memory_activity_is_not_bandwidth_percentage": True,
    }
    write_json(out / "profile-summary.json", summary)
    print(json.dumps({"conditions": len(report), "highest_observed_throughput": summary["highest_observed_throughput"],
                      "estimated_full_seconds": full}))


if __name__ == "__main__":
    main()
