"""Read-only views of the host: work roots, runs, LSF, the GPU and disks.

scripts/meiji_ia.py sends this directory over SSH and also imports the pure parts.
Keep this file compatible with the RHEL host's Python 3.6.
"""

import calendar
import csv
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{4}")
LABEL = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}")
ACTIVE = {"submitted", "preflight", "running", "finalizing"}
TERMINAL = {"completed", "failed", "gpu_busy", "cancelled"}
LSF_WAITING = {"PEND", "PSUSP", "WAIT"}
LSF_ENDED = {"DONE", "EXIT"}
STALE_SECONDS = 600
UNLISTED_SECONDS = 60  # LSF and the record are not read at the same instant.
SETUP_SECONDS = 1800
CLEANUP_SECONDS = 600  # The end of a run usually removes its worktree within minutes.
INPUT_DIRECTORY = "input-files"
REMOTE_SCRIPTS = Path(".agents/skills/tennis-meiji-ia/scripts/remote")
DRIVE_CONFIG = Path(".config/tennis-lab/rclone-drive.conf")
DRIVE_ROOT = "gdrive:tennis_lab"
DRIVE_RECORDS = "operations/meiji-ia"
STREAMS = ("stdout", "stderr", "job")
LOG_NAMES = (*(name + ".log" for name in STREAMS), "gpu.csv", "command.sh")
TAIL_BYTES = 256 * 1024
DISK_RESERVE = 50 * 10**9  # Bytes that a run leaves free for the other users of the system disk.


class Refused(ValueError):
    """An operation that stopped before its effect, with a reason the caller can act on."""

    def __init__(self, reason, detail, exit_code=1):
        super().__init__(detail)
        self.reason = reason
        self.exit_code = exit_code


def user_name():
    import pwd

    return pwd.getpwuid(os.getuid()).pw_name


def base_dir():
    """Return the directory that holds one work root per task."""
    return Path(os.environ.get("TENNIS_MEIJI_IA_BASE") or "/hpc_share/" + user_name())


def host_root(value=None):
    """Resolve a work root from its name under the base, or from an absolute path."""
    return base_dir() / (value or os.environ.get("TENNIS_MEIJI_IA_ROOT") or ".")


def work_roots():
    base = base_dir()
    return [path for path in (base, *sorted(base.iterdir())) if (path / "runs").is_dir()]


def find_run(run_id):
    matches = [root / "runs" / run_id for root in work_roots() if (root / "runs" / run_id).is_dir()]
    if len(matches) != 1:
        raise Refused("run_not_found" if not matches else "run_ambiguous", f"{len(matches)} runs named {run_id}")
    return matches[0]


def tool_root(preferred=None):
    """Return a root with rclone installed. Drive access itself does not depend on the root."""
    roots = [preferred, *work_roots()] if preferred else work_roots()
    return next((path for path in roots if (path / "opt/system/bin/rclone").is_file()), base_dir())


def worktree(run):
    # Older runs used "src" before the project-relative path collision was fixed.
    return next((run / name for name in ("checkout", "src") if (run / name).is_dir()), None)


def staged_inputs(run):
    """Return the directory with a run's inputs, or a link that a job put in its place, or None."""
    path = run / INPUT_DIRECTORY
    return path if os.path.lexists(str(path)) else None


def worktree_kept(run, ended_at, now):
    """Return why an ended run still has its worktree or its inputs, or None."""
    if not ended_at:
        return None
    if worktree(run) is None:
        # The inputs go first, except in a cleanup by a version that does not know their directory.
        return {"reason": "inputs_left"} if staged_inputs(run) else None
    path = run / "control/cleanup.json"
    if path.is_file():
        result = json.loads(path.read_text(encoding="utf-8"))
        return {key: result[key] for key in ("reason", "detail", "files", "examples") if key in result}
    return {"reason": "cleanup_missing"} if now - parse_time(ended_at) >= CLEANUP_SECONDS else None


def run_text(args, *, timeout=8, env=None):
    return subprocess.run(  # noqa: UP022 - the host uses Python 3.6.
        args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", errors="replace",
        timeout=timeout, env=env,
    )


def checked_text(args, **kwargs):
    result = run_text(args, **kwargs)
    if result.returncode:
        raise ValueError(f"{args[0]} query failed")
    return result.stdout


def parse_time(value):
    return calendar.timegm(time.strptime(value, "%Y-%m-%dT%H:%M:%SZ"))


def describe(record, now, lsf_state=None):
    """Reduce a run record to its present state and times.

    ``lsf_state`` is "" for a job that LSF does not list, and None when LSF was not
    asked. Read LSF before the record: a job that LSF calls ended has then already
    written its terminal record.
    """
    state = record["state"]
    if record["schema_version"] != 1 or state not in ACTIVE | TERMINAL:
        raise ValueError("unsupported run record")
    heartbeat = parse_time(record["heartbeat_at"])
    if state in ACTIVE:
        silence = now - heartbeat
        if lsf_state is None:
            state = "unknown" if silence >= STALE_SECONDS else state
        elif lsf_state in LSF_WAITING:
            state = "pending"
        elif lsf_state in LSF_ENDED or not lsf_state and silence >= (
            UNLISTED_SECONDS if record["lsf_job_id"] else SETUP_SECONDS
        ):
            state = "lost"
    first = {event["state"]: event["at"] for event in reversed(record["history"])}
    started, ended = first.get("preflight"), record["ended_at"]
    stop = parse_time(ended) if ended else heartbeat if state in {"lost", "unknown"} else now
    return {
        "run_id": record["run_id"], "session": record["session"], "issue": record["issue"],
        "queue": record["resources"].get("queue", "gpu"), "lsf_job_id": record["lsf_job_id"],
        "state": state, "reason": record["reason"], "after": record.get("after"),
        "submitted_at": first["submitted"], "started_at": started, "ended_at": ended,
        "seconds": int(stop - parse_time(started)) if started else 0,
    }


def lsf_jobs():
    """Map this user's run IDs to LSF states. LSF forgets a job an hour after it ends."""
    result = run_text(["bjobs", "-a", "-noheader", "-o", "stat job_name"], env=dict(os.environ, LC_ALL="C"))
    if result.returncode and "No job found" not in result.stdout + result.stderr:
        raise ValueError("bjobs unavailable")
    jobs = {}
    for line in result.stdout.splitlines():
        state, _, name = line.strip().partition(" ")
        if name.startswith("tl-") and RUN_ID.fullmatch(name[3:]):
            jobs[name[3:]] = state
    return jobs


def tail_lines(path, count):
    with path.open("rb") as handle:
        handle.seek(max(0, os.fstat(handle.fileno()).st_size - TAIL_BYTES))
        return handle.read(TAIL_BYTES).decode("utf-8", errors="replace").splitlines()[-count:]


def status(run_id=None, lines=20):
    """Describe every run of every work root, or one run with its record and logs."""
    jobs = _observe(lsf_jobs)
    now = time.time()
    runs = []
    unreadable = []
    for root in work_roots():
        for path in (root / "runs").glob((run_id or "*") + "/record/status.json"):
            run = path.parents[1]
            if not RUN_ID.fullmatch(run.name):
                continue
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                view = describe(record, now, None if jobs is None else jobs.get(run.name, ""))
            except (OSError, ValueError, KeyError, TypeError):
                unreadable.append(run.name)
                continue
            view.update(root=os.path.relpath(str(root), str(base_dir())), worktree=worktree(run) is not None,
                        inputs=staged_inputs(run) is not None,
                        worktree_kept=_observe(worktree_kept, run, view["ended_at"], now))
            if run_id:
                view.update(
                    record=record, run_dir=str(run),
                    result_files=sorted(item.name for item in (run / "result-files").glob("*"))[:50],
                )
            if run_id and lines:
                view["logs"] = {name: _observe(tail_lines, path.parent / (name + ".log"), lines) for name in STREAMS}
            runs.append(view)
    return {"runs": runs, "unreadable": unreadable, "lsf_answered": jobs is not None}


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
    compute_pids = []
    foreign_pids = []
    processes = query(["nvidia-smi", "--query-compute-apps=pid", fmt])
    for line in processes.splitlines():
        pid = int(line.strip())
        if pid <= 0:
            raise ValueError("invalid GPU process ID")
        compute_pids.append(pid)
        try:
            if process_owner(pid) == os.getuid():
                continue
        except (PermissionError, FileNotFoundError):
            # procfs can hide another user's PID. Recheck on the next sample.
            pass
        foreign_pids.append(pid)
    return {
        "name": name, "memory_mib": int(memory), "utilization_pct": int(utilization),
        "power_w": float(power), "compute_pids": compute_pids, "foreign_pids": foreign_pids,
    }


def gpu_queue():
    """List unfinished jobs of all users on the gpu queue, without naming other users."""
    result = run_text(["bjobs", "-u", "all", "-q", "gpu", "-noheader", "-o", "user stat job_name"],
                      env=dict(os.environ, LC_ALL="C"))
    if result.returncode and "No unfinished job found" not in result.stdout + result.stderr:
        raise ValueError("bjobs unavailable")
    jobs = []
    for line in result.stdout.splitlines():
        user, state, name = line.split(None, 2)
        mine = user == user_name()
        jobs.append({"mine": mine, "state": state, "name": name.strip() if mine else None})
    return jobs


def system_disk():
    """Return the free and used bytes behind /tmp and /var/tmp, where every user of the host writes."""
    free, used = checked_text(["df", "-B1", "--output=avail,used", "/tmp"]).split()[-2:]
    return int(free), int(used)


def quotas():
    """Map each file system that limits this user to the free and used bytes."""
    result = {}
    # quota prints KiB: filesystem, blocks, quota, limit, grace, files, ...
    for line in run_text(["quota", "-w"]).stdout.splitlines()[2:]:
        fields = line.split()
        used, soft = (int(value.rstrip("*")) * 1024 for value in fields[1:3])
        if soft:
            result[fields[0]] = (soft - used, used)
    return result


def share_disk():
    """Return the file system that holds the work roots, and its free bytes for all users together."""
    device, free = checked_text(["df", "-B1", "--output=source,avail", str(base_dir())]).split()[-2:]
    return device, int(free)


def require_space(inputs):
    """Refuse a run without room for its temporary files on the system disk or its inputs on the share.

    Return the command that told the free space of the share: quota, or df if quota does not
    know it, or None if there are no inputs.
    """
    free, _ = system_disk()
    if free < DISK_RESERVE:
        raise Refused("disk_low", f"/tmp has {free / 1e9:.1f} GB free; a run must leave "
                                  f"{DISK_RESERVE / 1e9:.0f} GB to other users")
    if not inputs:
        return None
    device, free = share_disk()
    limited = _observe(quotas) or {}
    source = "quota" if device in limited else "df"
    free = limited[device][0] if source == "quota" else free
    if free < inputs:
        note = "" if source == "quota" else ", which counts all users, because quota reports nothing for it"
        raise Refused("share_low", f"/hpc_share has {free / 1e9:.3f} GB free and the inputs need "
                                   f"{inputs / 1e9:.3f} GB (from {source}{note})")
    return source


def _own_gb(shared):
    size = run_text(["du", "-s", "-B1", shared + "/" + user_name()], timeout=30).stdout.split()
    return round(int(size[0]) / 1e9, 1) if size else 0.0


def disks():
    """Report the space this user can still write, by location."""
    share, _ = share_disk()
    result: dict = {}
    for device, (free, used) in quotas().items():
        # The device of a home quota can name another user's directory.
        result["/hpc_share" if device == share else "home"] = {
            "free_gb": round(free / 1e9, 1), "used_gb": round(used / 1e9, 1),
        }
    free, used = system_disk()
    result["system"] = {"free_gb": round(free / 1e9, 1), "used_gb": round(used / 1e9, 1), "low": free < DISK_RESERVE,
                        "mine_gb": {path: _observe(_own_gb, path) for path in ("/tmp", "/var/tmp")}}
    return result


def describe_root(root):
    """Identify a root by the environment inputs that its bootstrap recorded."""
    cache = root / "cache"
    runs = [path for path in (root / "runs").iterdir() if RUN_ID.fullmatch(path.name)]
    commit = _observe(lambda: (cache / "environment-commit").read_text().strip())
    inputs = _observe(lambda: hashlib.sha256((cache / "environment-inputs").read_bytes()).hexdigest())
    return {
        "name": os.path.relpath(str(root), str(base_dir())), "commit": commit, "inputs_sha256": inputs,
        "runs": len(runs), "worktrees": sum(worktree(run) is not None for run in runs),
    }


def _drive_access(root, write):
    rclone = root / "opt/system/bin/rclone"
    config = Path.home() / DRIVE_CONFIG
    if not rclone.is_file() or not config.is_file() or config.stat().st_mode & 0o077:
        return False
    args = [str(rclone), "--config", str(config), "--retries", "1"]
    if not write:
        checked_text([*args, "lsf", "--max-depth", "1", f"{DRIVE_ROOT}/{DRIVE_RECORDS}"], timeout=20)
        return True
    with tempfile.TemporaryDirectory() as temp:
        probe = Path(temp) / "probe"
        probe.write_text("meiji-ia doctor\n", encoding="utf-8")
        dest = f"{DRIVE_ROOT}/{DRIVE_RECORDS}/.doctor-{Path(temp).name}"
        try:
            checked_text([*args, "copyto", str(probe), dest], timeout=20)
        finally:
            # The upload may have succeeded even if its acknowledgement was lost.
            run_text([*args, "deletefile", dest], timeout=20)
        return True


def _artifacts_match(root):
    script = root / "checkout" / REMOTE_SCRIPTS / "env.sh"
    return run_text(["bash", "-c", 'source "$1" --job', "probe", str(script)], timeout=60,
                    env=dict(os.environ, TENNIS_MEIJI_IA_ROOT=str(root))).returncode == 0


def _observe(probe, *args):
    try:
        return probe(*args)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def doctor(root=None):
    """Check the shared services, and one root's files and Drive writes when it is named."""
    roots = work_roots()
    target = host_root(root) if root else None
    with ThreadPoolExecutor() as pool:
        checks = {
            "gpu": pool.submit(_observe, gpu_sample, checked_text),
            "gpu_queue": pool.submit(_observe, gpu_queue),
            "queues": pool.submit(_observe, lambda: dict(
                line.split() for line in checked_text(
                    ["bqueues", "-noheader", "-o", "queue_name status", "gpu", "cpu"]).splitlines())),
            "disks": pool.submit(_observe, disks),
            "drive": pool.submit(_observe, _drive_access, tool_root(target), bool(root)),
            "roots": pool.submit(lambda: [describe_root(path) for path in roots]),
        }
        if target and target.is_dir():
            checks["artifacts_match"] = pool.submit(_observe, _artifacts_match, target)
        report = {name: check.result() for name, check in checks.items()}
    if target:
        report["root_mode"] = format(stat.S_IMODE(target.stat().st_mode), "04o") if target.is_dir() else None
    return report


if __name__ == "__main__":
    action, arguments = sys.argv[1:]
    print(json.dumps({"status": status, "doctor": doctor}[action](**json.loads(arguments))))
