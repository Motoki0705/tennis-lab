"""Read-only host probes, also sent over SSH by scripts/meiji_ia.py.

Keep this file standalone and compatible with the RHEL host's Python 3.6.
"""

import csv
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{4}")
LABEL = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}")
ACTIVE = {"submitted", "preflight", "running", "finalizing"}
TERMINAL = {"completed", "failed", "gpu_busy", "cancelled"}
REMOTE_SCRIPTS = Path(".agents/skills/tennis-meiji-ia/scripts/remote")
DRIVE_CONFIG = Path(".config/tennis-lab/rclone-drive.conf")
DRIVE_ROOT = "gdrive:tennis_lab"
LOG_NAMES = ("stdout.log", "stderr.log", "job.log", "gpu.csv", "command.sh")
TAIL_BYTES = 8192


def host_root(value=None):
    return Path(value or os.environ.get("TENNIS_MEIJI_IA_ROOT") or "/hpc_share/" + user_name())


def user_name():
    import pwd

    return pwd.getpwuid(os.getuid()).pw_name


def run_text(args, *, timeout=8, env=None):
    return subprocess.run(  # noqa: UP022 - the host uses Python 3.6.
        args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", errors="replace",
        timeout=timeout, env=env,
    )


def process_owner(pid):
    return os.stat(f"/proc/{pid}").st_uid


def gpu_sample(query):
    """Sample the sole physical GPU without starting a CUDA context."""
    fmt = "--format=csv,noheader,nounits"
    gpu = query(["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu,power.draw", fmt])
    rows = list(csv.reader(gpu.splitlines(), skipinitialspace=True))
    if len(rows) != 1 or len(rows[0]) != 4:
        raise ValueError("expected one physical GPU")
    name, memory, utilization, power = rows[0]
    result = {
        "name": name, "memory_mib": int(memory), "utilization_pct": int(utilization),
        "power_w": float(power), "compute_pids": [], "foreign_pids": [],
    }
    processes = query(["nvidia-smi", "--query-compute-apps=pid", fmt])
    for line in processes.splitlines():
        pid = int(line.strip())
        if pid <= 0:
            raise ValueError("invalid GPU process ID")
        result["compute_pids"].append(pid)
        try:
            if process_owner(pid) == os.getuid():
                continue
        except (PermissionError, FileNotFoundError):
            # procfs can hide another user's PID. Recheck on the next sample.
            pass
        result["foreign_pids"].append(pid)
    return result


def _checked_query(args):
    result = run_text(args)
    if result.returncode:
        raise ValueError(f"{args[0]} query failed")
    return result.stdout


def _home_space(home):
    fs = os.statvfs(str(home))
    result = {"filesystem_free_bytes": fs.f_bavail * fs.f_frsize}
    try:
        quota = run_text(["quota", "-w"])
    except (OSError, subprocess.TimeoutExpired):
        result["quota_available"] = False
        return result
    # quota prints KiB: filesystem, blocks, quota, limit, grace, files, ...
    rows = []
    for line in quota.stdout.splitlines()[2:]:
        fields = line.split()
        if len(fields) >= 4 and all(value.rstrip("*").isdigit() for value in fields[1:4]):
            used, soft, hard = (int(value.rstrip("*")) for value in fields[1:4])
            rows.append({
                "used_bytes": used * 1024, "soft_limit_bytes": soft * 1024,
                "hard_limit_bytes": hard * 1024,
                "free_bytes": max(0, hard - used) * 1024 if hard else None,
            })
    result["quota_available"] = bool(rows)
    result["user_quota"] = rows
    return result


def _drive_write_probe(root):
    rclone = root / "opt/system/bin/rclone"
    config = Path.home() / DRIVE_CONFIG
    if not rclone.is_file() or not config.is_file() or config.stat().st_mode & 0o077:
        return False
    with tempfile.TemporaryDirectory() as temp:
        probe = Path(temp) / "probe"
        probe.write_text("meiji-ia doctor\n", encoding="utf-8")
        dest = f"{DRIVE_ROOT}/operations/meiji-ia/.doctor-{Path(temp).name}"
        args = [str(rclone), "--config", str(config), "--retries", "1"]
        try:
            _checked_query(args + ["copyto", str(probe), dest])
        finally:
            # The upload may have succeeded even if its acknowledgement was lost.
            run_text(args + ["deletefile", dest])
        return True


def _observe(probe, *args):
    try:
        return probe(*args)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def doctor(root):
    home = Path.home()
    exists = root.is_dir()
    mode = stat.S_IMODE(root.stat().st_mode) if exists else None
    env = root / "checkout" / REMOTE_SCRIPTS / "env.sh"
    environment = _observe(lambda: run_text(
        ["bash", "-c", 'source "$1" --job', "probe", str(env)], timeout=25,
        env=dict(os.environ, TENNIS_MEIJI_IA_ROOT=str(root)),
    ).returncode == 0) if exists else False
    queue = _observe(lambda: _checked_query(
        ["bqueues", "-noheader", "-o", "queue_name status", "gpu"]
    ).strip().split())
    gpu = _observe(lambda: gpu_sample(_checked_query))
    drive = _observe(lambda: _drive_write_probe(root))
    stamp = _observe(lambda: (root / "cache/environment-commit").read_text().strip())
    return {
        "root": {"exists": exists, "mode": format(mode, "04o") if mode is not None else None},
        "home": _observe(lambda: _home_space(home)),
        "environment": {
            "artifacts_match": environment, "commit": stamp,
            "inputs_recorded": bool(_observe(lambda: (root / "cache/environment-inputs").stat().st_size)),
        },
        "lsf_gpu_queue": queue[1] if queue and len(queue) == 2 and queue[0] == "gpu" else None,
        "gpu": gpu,
        "drive_writable": bool(drive),
    }


def lsf_jobs():
    result = run_text(["bjobs", "-a", "-noheader", "-o", "jobid stat job_name"], env=dict(os.environ, LC_ALL="C"))
    if result.returncode and "No job found" not in (result.stdout + result.stderr):
        raise ValueError("bjobs unavailable")
    jobs = []
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) == 3:
            job_id, state, name = fields
            if job_id.isdigit() and name.startswith("tl-") and RUN_ID.fullmatch(name[3:]):
                jobs.append({"lsf_job_id": job_id, "run_id": name[3:], "state": state})
    return jobs


def tail(path):
    with path.open("rb") as handle:
        handle.seek(max(0, os.fstat(handle.fileno()).st_size - TAIL_BYTES))
        return handle.read(TAIL_BYTES).decode("utf-8", errors="replace").splitlines()[-20:]


def status(root, run_id):
    errors = []
    jobs = _observe(lsf_jobs)
    if jobs is None:
        errors.append("lsf_query_failed")
    runs = []
    for path in sorted((root / "runs").glob("*/record/status.json"), reverse=True):
        run = path.parents[1].name
        if not RUN_ID.fullmatch(run) or run_id and run_id != run:
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            logs = {}
            if run_id:
                for name in LOG_NAMES[:3]:
                    lines = _observe(tail, path.parent / name)
                    if lines is not None:
                        logs[name] = lines
            runs.append({"status": value, "logs": logs, "run_id": run})
        except (ValueError, OSError):
            errors.append("record_unreadable:" + run)
    return {
        "root_exists": root.is_dir(), "runs": runs,
        "lsf_jobs": [job for job in jobs or [] if not run_id or job["run_id"] == run_id],
        "errors": errors,
    }


if __name__ == "__main__":
    action, root_arg, run_arg = sys.argv[1:]
    root_path = host_root(root_arg)
    print(json.dumps(doctor(root_path) if action == "doctor" else status(root_path, run_arg)))
