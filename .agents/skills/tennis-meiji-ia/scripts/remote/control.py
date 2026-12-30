"""Stop runs, remove finished worktrees and build environments (host Python 3.6)."""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress

from probes import (
    DRIVE_RECORDS,
    DRIVE_ROOT,
    LSF_ENDED,
    TERMINAL,
    Refused,
    checked_text,
    describe,
    find_run,
    host_root,
    lsf_jobs,
    run_text,
    staged_inputs,
    tail_lines,
    tool_root,
    worktree,
)
from records import (
    file_digest,
    finish_command,
    lease,
    publish,
    queue_job,
    rclone_args,
    read_json,
    remove_inputs,
    remove_worktree,
    scratch_home,
    transition,
    utc_now,
    write_json,
)

CANCEL_SECONDS = 45  # LSF allows about 18 seconds from the first signal to SIGKILL.
WORKERS = 8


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


def _close(run, killed, wait=False):
    """Return the final record, after ending one that its supervisor left open."""
    path = run / "record/status.json"
    record = read_json(path)
    if record["state"] not in TERMINAL:
        # A submission in progress and a live supervisor hold this lock.
        with lease(run / ".lock", wait=wait):
            record = read_json(path)
            if record["state"] not in TERMINAL:
                state, reason = ("cancelled", "bkill") if killed else ("failed", "job_lost")
                transition(record, state, utc_now(), reason=reason, exit_code=1)
                publish(run.parents[1], run / "record", record)
    return record


def cancel(run_id):
    """Stop a run, and close the record that a job without a supervisor cannot close."""
    run = find_run(run_id)
    jobs = lsf_jobs()
    record = read_json(run / "record/status.json")
    state = describe(record, time.time(), jobs.get(run_id, ""))["state"]
    changed = state not in TERMINAL
    stopped = bool(changed and state != "lost" and record["lsf_job_id"])
    if stopped:
        _stop(run_id, record["lsf_job_id"])
    try:
        record = _close(run, killed=state != "lost", wait=stopped)
    except BlockingIOError as exc:
        raise Refused("run_busy", "the run is still being submitted or finalized") from exc
    if changed and (state == "lost" or not any(event["state"] == "preflight" for event in record["history"])):
        # LSF only runs the end of jobs that it started.
        subprocess.Popen(finish_command(run), shell=True, start_new_session=True, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {"state": record["state"], "reason": record["reason"], "changed": changed}


def finish(run_id):
    """Remove what an ended run no longer needs.

    LSF calls this after the job has returned its slot. The host's LSF tracks processes,
    so a job only ends once everything that it started has ended too.
    """
    run = find_run(run_id)
    # The supervisor normally closed the record and removed its scratch directory. It cannot after SIGKILL.
    _close(run, killed="SIG_TERM_USER" in os.environ.get("LSB_JOBEXIT_INFO", ""), wait=True)
    with suppress(OSError):
        shutil.rmtree(str(scratch_home() / run.name), ignore_errors=True)
    inputs = staged_inputs(run)
    if inputs:  # They also go if Drive cannot be read below. ``cleanup`` reports what could not be removed.
        with suppress(OSError):
            remove_inputs(inputs)
    try:
        result = cleanup([run_id], apply=True, wait=True)["runs"][0]
    except Refused as exc:
        result = {"run_id": run_id, "action": "keep", "reason": "check_failed", "detail": exc.reason}
    write_json(run / "control/cleanup.json", dict(result, at=utc_now()))
    return result


def _unsaved_files(run, source):
    """List what the job created, changed or moved into its worktree, which nothing else keeps."""
    tracked = set(checked_text(
        ["git", "-C", str(source), "ls-files", "-z", "--recurse-submodules"], timeout=None).split("\0"))
    listing = checked_text([
        "find", str(source), "(", "-type", "f", "-o", "-type", "l", ")", "-not", "-name", ".git",
        "-not", "-path", "*/__pycache__/*", "-printf", "%C@ %P\\0",
    ], timeout=None)  # Many minutes when the share is busy.
    # The control scripts are the last files written before the job is queued. A file that
    # arrives with its directory keeps its times, so only Git can tell that it is new.
    queued = (run / "control/lsf_job.py").stat().st_mtime
    files = (entry.split(" ", 1) for entry in listing.split("\0") if entry)
    return sorted(path for changed, path in files
                  if float(changed) > queued or path not in tracked and path != ".venv")


def _saved_records(runs):
    """Read the checksums of these runs' Drive records in one listing."""
    try:
        listing = checked_text([
            *rclone_args(tool_root(), "lsjson", "--recursive", "--files-only", "--hash", "--fast-list"),
            *(part for run in runs for part in ("--include", f"/*/{run.name}/status.json")),
            DRIVE_ROOT + "/" + DRIVE_RECORDS,
        ], timeout=60)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        raise Refused("drive_unavailable", "cannot read the saved records") from exc
    return {item["Path"].split("/")[1]: item.get("Hashes", {}).get("md5") for item in json.loads(listing)}


def cleanup(run_ids, apply=False, discard=False, wait=False):
    """Remove inputs, and worktrees whose record is final on Drive and whose files are all kept elsewhere."""
    runs = [find_run(run_id) for run_id in run_ids]
    saved = _saved_records(runs)

    def inspect(run):
        path = run / "record/status.json"
        record = read_json(path)
        if record["state"] not in TERMINAL:
            return {"action": "keep", "reason": "not_finished"}
        with lease(run / ".lock", wait=wait):
            source, inputs = worktree(run), staged_inputs(run)
            if inputs and apply:  # Copies of what Drive has and temporary files. Results belong elsewhere.
                remove_inputs(inputs)
            if source is None:
                return {"action": ("removed" if apply else "removable") if inputs else "none"}
            if record["lsf_job_id"]:  # Otherwise nothing has run in this worktree.
                # A cancelled job has only seconds to save its final record.
                if saved.get(run.name) != file_digest(path) and not (
                        apply and publish(run.parents[1], run / "record", record)):
                    return {"action": "keep", "reason": "record_not_on_drive"}
                files = [] if discard else _unsaved_files(run, source)
                if files:
                    return {"action": "keep", "reason": "unsaved_files", "files": len(files), "examples": files[:5]}
            if not apply:
                return {"action": "removable"}
            remove_worktree(run, source)
            return {"action": "removed"}

    def attempt(run):
        try:
            return dict(run_id=run.name, **inspect(run))
        except BlockingIOError:
            return {"run_id": run.name, "action": "keep", "reason": "run_busy"}
        except (OSError, ValueError, KeyError) as exc:
            return {"run_id": run.name, "action": "keep", "reason": "check_failed",
                    "detail": f"{type(exc).__name__}: {exc}"}

    with ThreadPoolExecutor(WORKERS) as pool:
        return {"runs": list(pool.map(attempt, runs))}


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
        actions: dict = {"cancel": cancel, "cleanup": cleanup, "finish": finish, "bootstrap": bootstrap}
        reply = actions[action](**json.loads(arguments))
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        detail = exc.strerror if isinstance(exc, OSError) else str(exc)
        print(json.dumps({"reason": getattr(exc, "reason", "control_failed"), "detail": detail}))
        sys.exit(1)
    print(json.dumps(reply))
