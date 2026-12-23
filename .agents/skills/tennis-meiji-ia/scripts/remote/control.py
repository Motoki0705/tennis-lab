"""Stop runs and build environments (host Python 3.6)."""

import json
import os
import re
import shlex
import subprocess
import sys
import time

from probes import (
    LSF_ENDED,
    TERMINAL,
    Refused,
    describe,
    find_run,
    host_root,
    lsf_jobs,
    run_text,
    tail_lines,
)
from records import (
    lease,
    publish,
    queue_job,
    read_json,
    transition,
    utc_now,
)

CANCEL_SECONDS = 45  # LSF allows about 18 seconds from the first signal to SIGKILL.


def _stop(run_id, job):
    """Kill an LSF job and wait until LSF has seen it end."""
    reply = run_text(["bkill", job], timeout=30, env=dict(os.environ, LC_ALL="C"))
    deadline = time.time() + CANCEL_SECONDS
    while lsf_jobs().get(run_id, "EXIT") not in LSF_ENDED:
        if reply.returncode:
            raise Refused("bkill_failed", (reply.stderr or reply.stdout).strip())
        if time.time() >= deadline:
            raise Refused("run_busy", "LSF is still stopping the job")
        time.sleep(1)


def cancel(run_id):
    """Stop a run, and close the record that a job without a supervisor cannot close."""
    run = find_run(run_id)
    path = run / "record/status.json"
    jobs = lsf_jobs()
    record = read_json(path)
    state = describe(record, time.time(), jobs.get(run_id, ""))["state"]
    changed = state not in TERMINAL
    if changed and state != "lost" and record["lsf_job_id"]:
        _stop(run_id, record["lsf_job_id"])
    try:
        # A submission in progress and a live supervisor hold this lock.
        with lease(run / ".lock"):
            record = read_json(path)
            if record["state"] not in TERMINAL:
                end = ("failed", "job_lost") if state == "lost" else ("cancelled", "bkill")
                transition(record, end[0], utc_now(), reason=end[1], exit_code=1)
                publish(run.parents[1], run / "record", record)
    except BlockingIOError as exc:
        raise Refused("run_busy", "the run is still being submitted or finalized") from exc
    return {"state": record["state"], "reason": record["reason"], "changed": changed}


def bootstrap(root, commit, script=None):
    """Report a root's environment. ``script`` also queues its build unless one is waiting."""
    path = host_root(root)
    recorded = path / "cache/environment-commit"
    if recorded.is_file():
        built = recorded.read_text().strip()
        if built != commit:
            raise Refused("root_in_use", f"this root was built for {built}; use another name")
        if (path / "cache/job-artifacts.sha256").is_file():
            return {"state": "ready"}
    name = "tl-env-" + path.name
    logs = path / "cache/bootstrap"
    listing = run_text(["bjobs", "-J", name, "-noheader", "-o", "jobid stat"], env=dict(os.environ, LC_ALL="C"))
    jobs = [line.split() for line in listing.stdout.splitlines() if re.match(r"\s*[0-9]", line)]
    if not jobs and script:
        logs.mkdir(parents=True, mode=0o700, exist_ok=True)
        builder = logs / "bootstrap.sh"
        builder.write_text(script, encoding="utf-8")
        # LSF delivers its own output file only when the job ends.
        command = " ".join(shlex.quote(str(part)) for part in ("bash", builder, commit))
        jobs = [[queue_job("-q", "cpu", "-n", "4", "-J", name, "-o", str(logs / "%J.lsf"),
                           f'{command} > {shlex.quote(str(logs))}/"$LSB_JOBID".log 2>&1',
                           TENNIS_MEIJI_IA_ROOT=str(path), MAX_JOBS="4"), "PEND"]]
    newest = max(logs.glob("*.log"), key=lambda log: log.stat().st_mtime, default=None)
    lines = tail_lines(newest, 2000) if newest else []
    steps = [line for line in lines if line.startswith("[bootstrap]")]
    return {"state": "building" if jobs else "failed", "progress": steps[-1] if steps else jobs[0][1] if jobs else None,
            "log": lines[-40:]}


if __name__ == "__main__":
    os.umask(0o077)
    try:
        action, arguments = sys.argv[1:]
        reply = {"cancel": cancel, "bootstrap": bootstrap}[action](**json.loads(arguments))
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        detail = exc.strerror if isinstance(exc, OSError) else str(exc)
        print(json.dumps({"reason": getattr(exc, "reason", "control_failed"), "detail": detail}))
        sys.exit(1)
    print(json.dumps(reply))
