"""Pin a workload in Git and hand it to LSF."""

import argparse
import hashlib
import json
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

from environment_inputs import input_tree
from probes import (
    LABEL,
    RUN_ID,
    TERMINAL,
    Refused,
    checked_text,
    describe,
    find_run,
    gpu_queue,
    gpu_sample,
    host_root,
    lsf_jobs,
    require_space,
)
from records import (
    OUTPUT_DIRECTORY,
    SOURCE_DIRECTORY,
    drive_uri,
    finish_command,
    lease,
    publish,
    queue_job,
    rclone_args,
    read_json,
    remove_worktree,
    require_private_root,
    transition,
    utc_now,
    write_json,
)

HOST_SCRIPTS = Path(__file__).resolve().parent
CONTROL_SCRIPTS = ("launch.sh", "records.py", "probes.py", "control.py", "lsf_job.py")
SHA = re.compile(r"[0-9a-f]{40}")
GIT_SECONDS = 900
# NFS latency bounds a checkout here, so parallel writers cut minutes to seconds.
GIT = ("git", "-c", "checkout.workers=32", "-c", "checkout.thresholdForParallelism=100")
QUEUE_MEMORY = {"gpu": "64G", "cpu": "8G"}


def git(repo, *args):
    try:
        return subprocess.check_output([*GIT, "-C", str(repo), *args], stderr=subprocess.PIPE, timeout=GIT_SECONDS)
    except subprocess.TimeoutExpired as exc:
        raise Refused("git_failed", f"git {args[0]} exceeded {GIT_SECONDS} seconds") from exc
    except subprocess.CalledProcessError as exc:
        # A remote URL can carry a token.
        message = re.sub(r"//[^/@\s]+@", "//", exc.stderr.decode("utf-8", errors="replace")).strip()
        raise Refused("git_failed", f"git {args[0]}: {message.splitlines()[-1] if message else exc.returncode}") from exc


def require_compatible(root, commit, fetch=None):
    checkout = root / "checkout"
    try:
        if fetch:
            # The run's worktree fetches its own submodules. The history also names some that no longer exist.
            git(checkout, "fetch", "--quiet", "--no-recurse-submodules", "origin", fetch)
        resolved = git(checkout, "rev-parse", "--verify", commit + "^{commit}").decode().strip()
    except Refused as exc:
        raise Refused("commit_unavailable", f"commit is not available in checkout; push it first ({exc})") from exc
    if resolved != commit:
        raise Refused("commit_unavailable", "commit is not available as a commit in checkout")
    try:
        base = (root / "cache/environment-commit").read_text().strip()
        recorded = (root / "cache/environment-inputs").read_bytes()
        if not SHA.fullmatch(base) or not recorded or not (root / "cache/job-artifacts.sha256").is_file():
            raise ValueError("missing bootstrap metadata")
    except (OSError, ValueError) as exc:
        raise Refused("environment_missing", "environment input record unavailable; bootstrap this root") from exc
    if input_tree(checkout, base) != recorded:
        raise Refused("environment_missing", "environment input record does not match its bootstrap commit")
    if input_tree(checkout, commit) != recorded:
        raise Refused("environment_incompatible",
                      "uv.lock or build inputs differ; bootstrap the run commit in a separate root")
    return hashlib.sha256(git(checkout, "show", commit + ":uv.lock")).hexdigest()


def create_run(root, run_id=None):
    """Claim a run directory. A caller that chose the ID can repeat a request without a second job."""
    while True:
        run = root / "runs" / (run_id or utc_now().replace("-", "").replace(":", "") + "-" + secrets.token_hex(2))
        try:
            run.mkdir(mode=0o700)
        except FileExistsError:
            if run_id:
                raise Refused("run_exists", "this run was already requested") from None
            continue
        return run


def branch_at(checkout, commit, requested):
    if requested:
        if git(checkout, "rev-parse", "--verify", requested + "^{commit}").decode().strip() != commit:
            raise Refused("branch_mismatch", "--branch must name a ref at --commit")
        return requested
    refs = git(
        checkout, "for-each-ref", "--points-at", commit, "--format=%(refname:short)",
        "refs/heads", "refs/remotes/origin",
    ).decode().splitlines()
    return refs[0] if len(refs) == 1 else None


def require_idle_gpu():
    jobs = [job for job in gpu_queue() if job["state"] != "PSUSP"]
    processes = gpu_sample(checked_text)["compute_pids"]
    if jobs or processes:
        raise Refused("gpu_in_use", f"{len(jobs)} unfinished gpu jobs, {len(processes)} compute processes", 75)


def start_condition(run_id):
    """Return the bsub options that hold a job until ``run_id`` has left LSF.

    The supervisor then requires that run to be completed. An LSF success condition
    would instead leave the job, and its record, waiting forever after a failure.
    """
    jobs = lsf_jobs()
    record = read_json(find_run(run_id) / "record/status.json")
    state = describe(record, time.time(), jobs.get(run_id, ""))["state"]
    if state == "completed":
        return []
    if state in TERMINAL or state == "lost" or not record["lsf_job_id"]:
        raise Refused("dependency_failed", f"--after {run_id} is {state}")
    return ["-w", f"ended({record['lsf_job_id']})"]


def drive_bytes(root, path):
    try:
        return json.loads(checked_text(rclone_args(root, "size", "--json", drive_uri(path)), timeout=120))["bytes"]
    except (ValueError, subprocess.TimeoutExpired) as exc:
        raise Refused("inputs_missing", f"cannot read the size of {path} on Drive") from exc


def reservation(memory, later):
    """Return the memory that LSF keeps for a job, in the syntax of ``rusage``.

    The last amount has no duration, so it holds until the job ends.
    """
    if later is None:
        return f"mem={memory}"
    return f"mem=({memory} {later['mb']}):duration=({later['after_minutes']}):decay=(0)"


def submit(root, args):
    checkout = root / "checkout"
    digest = require_compatible(root, args.commit, args.fetch)
    branch = branch_at(checkout, args.commit, args.branch)
    if args.input and not git(checkout, "ls-tree", args.commit, "--",
                              ".agents/skills/tennis-drive/references/manifest-pins.json"):
        raise Refused("inputs_unpinned", "--input requires a commit containing the tennis-drive manifest pins")
    inputs = [{"drive_path": path, "total_bytes": drive_bytes(root, path)} for path in args.input]
    require_space(sum(item["total_bytes"] for item in inputs))
    condition = start_condition(args.after) if args.after else []
    if args.if_idle:
        require_idle_gpu()
    run = create_run(root, args.run_id)
    source, record, control = (run / path for path in (SOURCE_DIRECTORY, "record", "control"))
    for directory in (record, control, run / OUTPUT_DIRECTORY):
        directory.mkdir()
    (record / "command.sh").write_text(
        "#!/usr/bin/env bash\nexec " + " ".join(shlex.quote(arg) for arg in args.command) + "\n",
        encoding="utf-8",
    )
    gpu = args.queue == "gpu"
    status = {
        "schema_version": 1, "run_id": run.name, "session": args.session,
        "provider": args.provider, "issue": args.issue, "lsf_job_id": None,
        "git": {"commit": args.commit, "branch": branch, "uv_lock_sha256": digest},
        "command": args.command, "resume_of": args.resume_of, "after": args.after,
        "resources": {
            "queue": args.queue, "cpus": args.cpus, "memory_mb": args.mem, "memory_later": args.mem_later,
            "wall_minutes": args.wall_minutes,
            "gpu_mode": args.gpu_mode if gpu else None, "gpu_wait_seconds": args.gpu_wait if gpu else None,
        },
        "drive_record": f"operations/meiji-ia/{args.session}/{run.name}",
        "record_synced_at": None, "inputs": inputs,
        "outputs": {"drive_path": args.outputs + "/" + run.name if args.outputs else None,
                    "last_saved_at": None},
        "gpu": {"preflight": None, "device": None, "foreign_process_detections": 0, "peak_memory_mib": 0},
        "warnings": [], "history": [],
    }
    allocation = ["-gpu", f"num=1:mode={args.gpu_mode}:j_exclusive=yes"] if gpu else []
    wall = ["-W", str(args.wall_minutes)] if args.wall_minutes else []
    with lease(run / ".lock"):
        transition(status, "submitted", utc_now())
        write_json(record / "status.json", status)
        reason = "worktree_setup_failed"
        try:
            git(checkout, "worktree", "add", "--detach", str(source), args.commit)
            git(source, "submodule", "update", "--init", "--recursive", "--depth", "1", "--jobs", "4")
            (source / ".venv").symlink_to(root / "venv", target_is_directory=True)
            for name in CONTROL_SCRIPTS:
                shutil.copyfile(str(HOST_SCRIPTS / name), str(control / name))
            reason = "submission_unconfirmed"
            job = " ".join(shlex.quote(str(arg)) for arg in (
                "bash", control / "launch.sh", "lsf_job.py", root, run.name))
            status["lsf_job_id"] = queue_job(
                "-q", args.queue, *allocation,
                "-n", str(args.cpus), "-R", f"span[hosts=1] rusage[{reservation(args.mem, args.mem_later)}]",
                "-J", "tl-" + run.name, "-o", str(record / "lsf.%J.out"), "-e", str(record / "lsf.%J.err"),
                "-Ep", finish_command(run), *wall, *condition, job,
            )
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            transition(status, "failed", utc_now(), reason=reason, exit_code=1)
            publish(root, record, status)
            with suppress(OSError):  # A job that LSF did accept refuses to start with this record.
                remove_worktree(run, source)
            print(f"run {run.name} failed: {reason}", file=sys.stderr)
            raise Refused(reason, f"run {run.name}: {exc}") from exc
        publish(root, record, status)
    return {key: status[key] for key in ("run_id", "lsf_job_id", "drive_record", "record_synced_at")}


def matching(pattern):
    def parse(value):
        if not pattern.fullmatch(value):
            raise argparse.ArgumentTypeError("invalid value: " + value)
        return value
    return parse


def _quantity(pattern, scales):
    def parse(value):
        match = re.fullmatch(pattern, value)
        if not match:
            raise argparse.ArgumentTypeError("invalid quantity: " + value)
        amount, unit = match.groups()
        return int(amount) * scales[unit]
    return parse


_memory = _quantity(r"([1-9][0-9]*)([MG])", {"M": 1, "G": 1024})


def _later(value):
    amount, separator, minutes = value.partition("@")
    if not separator:
        raise argparse.ArgumentTypeError("use MEM@TIME, such as 40G@90m")
    return {"mb": _memory(amount), "after_minutes": _quantity(r"([1-9][0-9]*)([mh])", {"m": 1, "h": 60})(minutes)}


def _drive_path(value, prefixes, min_parts):
    parts = value.split("/")
    if (len(parts) < min_parts or parts[0] not in prefixes
            or any(not LABEL.fullmatch(part) or part in {".", ".."} for part in parts)):
        raise argparse.ArgumentTypeError("use a Drive-root-relative path with named segments")
    return value


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("use a positive integer")
    return number


def add_arguments(parser):
    """Define a submission's options for both this script and scripts/meiji_ia.py."""
    parser.add_argument("--session", required=True, type=matching(LABEL),
                        help="label that groups run records on Drive, such as mono-fm-4891")
    parser.add_argument("--commit", type=matching(SHA), help="full SHA to run")
    parser.add_argument("--issue", type=positive)
    parser.add_argument("--provider", type=matching(LABEL), help="agent that submits: claude or codex")
    parser.add_argument("--branch", type=matching(re.compile(r"[A-Za-z0-9_][A-Za-z0-9_/.-]*")),
                        help="ref at --commit to record when several match")
    parser.add_argument("--queue", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--wall-minutes", type=positive, help="LSF run time limit")
    parser.add_argument("--mem", type=_memory, help="memory to reserve (default: 64G on gpu, 8G on cpu)")
    parser.add_argument("--mem-later", type=_later, metavar="MEM@TIME",
                        help="reserve only MEM once the job has run for TIME, such as 40G@90m: for a job that "
                             "has taken its memory by then, so that LSF does not count it twice")
    parser.add_argument("--cpus", type=int, choices=range(1, 17), default=1,
                        help="slots; the gpu queue can only start jobs with 1 (default: 1)")
    parser.add_argument("--outputs", type=lambda value: _drive_path(value, {"outputs"}, 4),
                        help="Drive directory outputs/<task>/<purpose>/<experiment> for the result files")
    parser.add_argument("--input", action="append", default=[],
                        type=lambda value: _drive_path(value, {"data", "ckpt"}, 2),
                        help="pinned Drive directory to download before the start (repeatable)")
    parser.add_argument("--after", type=matching(RUN_ID), metavar="RUN_ID",
                        help="start when this run has completed; cancel if it did not succeed")
    parser.add_argument("--if-idle", action="store_true",
                        help="refuse with exit code 75 while anyone holds or waits for the GPU")
    parser.add_argument("--resume-of", type=matching(RUN_ID), metavar="RUN_ID", help="record an earlier attempt")
    parser.add_argument("--gpu-wait", type=_quantity(r"([0-9]+)([smh])", {"s": 1, "m": 60, "h": 3600}), default=900,
                        help="how long a started job waits for GPU use outside LSF to clear (default: 15m)")
    parser.add_argument("--gpu-mode", choices=("exclusive_process", "shared"), default="exclusive_process",
                        help="use shared for several GPU processes inside this job")
    parser.add_argument("command", nargs=argparse.REMAINDER, metavar="-- COMMAND")


def finish_arguments(parser, args):
    if len(args.command) < 2 or args.command[0] != "--" or not args.command[1]:
        parser.error("provide a command after --")
    args.command = args.command[1:]
    args.mem = args.mem or _memory(QUEUE_MEMORY[args.queue])
    later = args.mem_later
    if later and later["mb"] >= args.mem:
        parser.error("--mem-later must be less memory than --mem")
    if later and args.wall_minutes and later["after_minutes"] >= args.wall_minutes:
        parser.error("--mem-later must begin before the job ends")
    inputs = sorted(args.input)
    for i, path in enumerate(inputs[1:], 1):
        if any(path == previous or path.startswith(previous + "/") for previous in inputs[:i]):
            parser.error("input paths must not overlap")


def main():
    if sys.argv[1:2] == ["--request"]:  # Already parsed by scripts/meiji_ia.py.
        args = argparse.Namespace(**json.loads(sys.argv[2]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        add_arguments(parser)
        args = parser.parse_args()
        if not args.commit:
            parser.error("--commit is required")
        finish_arguments(parser, args)
        args.run_id = args.fetch = None
    root = host_root()
    try:
        require_private_root(root)
        try:
            with lease(root / ".bootstrap.lock", shared=True):
                reply = submit(root, args)
        except BlockingIOError as exc:
            raise Refused("environment_busy", "a bootstrap is changing this root") from exc
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        detail = exc.strerror if isinstance(exc, OSError) else str(exc)
        print(f"meiji-ia: {detail}", file=sys.stderr)
        print(json.dumps({"reason": getattr(exc, "reason", "submission_failed"), "detail": detail}))
        return getattr(exc, "exit_code", 1)
    print(json.dumps(reply))
    return 0


if __name__ == "__main__":
    sys.exit(main())
