"""Pin a workload in Git, hand it to LSF, and remove verified run worktrees."""

import argparse
import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from probes import LABEL, REMOTE_SCRIPTS, RUN_ID, TERMINAL, host_root, run_text
from records import (
    OUTPUT_DIRECTORY,
    drive_uri,
    lease,
    rclone_args,
    read_json,
    require_private_root,
    transition,
    utc_now,
    write_json,
)

HOST_SCRIPTS = Path(__file__).resolve().parent
SHA = re.compile(r"[0-9a-f]{40}")


def git(repo, *args):
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], stderr=subprocess.PIPE, timeout=240,
    )


def require_compatible(root, commit):
    checkout = root / "checkout"
    try:
        resolved = git(checkout, "rev-parse", "--verify", commit + "^{commit}").decode().strip()
    except subprocess.CalledProcessError as exc:
        raise ValueError("commit is not available in checkout; fetch or push it first") from exc
    if resolved != commit:
        raise ValueError("commit is not available as a commit in checkout")
    try:
        base = (root / "cache/environment-commit").read_text().strip()
        if not SHA.fullmatch(base) or not (root / "cache/job-artifacts.sha256").is_file():
            raise ValueError("missing bootstrap metadata")
        extension = Path((root / "cache/extension-path").read_text().strip())
        sources = read_json(extension / "build.json")["setup_inputs"]["sources"]
        if not isinstance(sources, dict) or not sources:
            raise ValueError("missing recorded build sources")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError("environment metadata unavailable; run bootstrap.sh for this root") from exc

    lock = git(checkout, "show", commit + ":uv.lock")
    paths = [
        "uv.lock", ".python-version", "pyproject.toml", "third_party/DINO", "third_party/dinov3",
        "scripts/ci_metrics/system-deps.json", str(REMOTE_SCRIPTS / "build-constraints.txt"),
        str(REMOTE_SCRIPTS / "env.sh"),
    ]
    paths.extend(path for path in sources if not path.startswith("third_party/"))
    diff = git(checkout, "diff", "--name-only", base, commit, "--", *sorted(set(paths)))
    if diff:
        raise ValueError("uv.lock or build inputs differ; bootstrap the run commit in a separate root")
    return hashlib.sha256(lock).hexdigest()


def create_run(root):
    while True:
        run = root / "runs" / (utc_now().replace("-", "").replace(":", "") + "-" + secrets.token_hex(2))
        try:
            run.mkdir(mode=0o700)
        except FileExistsError:
            continue
        return run


def branch_at(checkout, commit, requested):
    if requested:
        if git(checkout, "rev-parse", "--verify", requested + "^{commit}").decode().strip() != commit:
            raise ValueError("--branch must name a ref at --commit")
        return requested
    refs = git(
        checkout, "for-each-ref", "--points-at", commit, "--format=%(refname:short)",
        "refs/heads", "refs/remotes/origin",
    ).decode().splitlines()
    return refs[0] if len(refs) == 1 else None


def seed_drive(root, record, status):
    synced = utc_now()
    published = dict(status, record_synced_at=synced)
    destination = drive_uri(status["drive_record"])
    try:
        with tempfile.TemporaryDirectory(dir=str(record.parent), prefix=".submit-") as stage:
            shutil.copyfile(str(record / "command.sh"), str(Path(stage) / "command.sh"))
            write_json(Path(stage) / "status.json", published)
            if run_text(rclone_args(root, "copy", "--checksum", stage, destination), timeout=12).returncode:
                raise ValueError("Drive upload failed")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        status["warnings"].append("submitted_record_not_saved")
    else:
        status["record_synced_at"] = synced


def submit(root, args):
    checkout = root / "checkout"
    digest = require_compatible(root, args.commit)
    branch = branch_at(checkout, args.commit, args.branch)
    if args.input and not git(checkout, "ls-tree", args.commit, "--",
                              ".agents/skills/tennis-drive/references/manifest-pins.json"):
        raise ValueError("--input requires a commit containing the tennis-drive manifest pins")
    run = create_run(root)
    source, record, control = (run / path for path in ("src", "record", "control"))
    for directory in (record, control, run / OUTPUT_DIRECTORY):
        directory.mkdir()
    (record / "command.sh").write_text(
        "#!/usr/bin/env bash\nexec " + " ".join(shlex.quote(arg) for arg in args.command) + "\n",
        encoding="utf-8",
    )
    status_path = record / "status.json"
    status = {
        "schema_version": 1, "run_id": run.name, "session": args.session,
        "provider": args.provider, "issue": args.issue, "lsf_job_id": None,
        "git": {"commit": args.commit, "branch": branch, "uv_lock_sha256": digest},
        "command": args.command, "resume_of": args.resume_of,
        "resources": {"cpus": args.cpus, "memory_mb": args.mem, "gpu_wait_seconds": args.gpu_wait},
        "drive_record": f"operations/meiji-ia/{args.session}/{run.name}",
        "record_synced_at": None, "inputs": [{"drive_path": path} for path in args.input],
        "outputs": {"drive_path": args.outputs + "/" + run.name if args.outputs else None,
                    "last_saved_at": None},
        "gpu": {"preflight": None, "device": None, "foreign_process_detections": 0, "peak_memory_mib": 0},
        "warnings": [], "history": [],
    }
    with lease(run / ".lock"):
        transition(status, "submitted", utc_now())
        write_json(status_path, status)
        reason = "worktree_setup_failed"
        try:
            git(checkout, "worktree", "add", "--detach", str(source), args.commit)
            git(source, "submodule", "update", "--init", "--recursive", "--depth", "1")
            (source / ".venv").symlink_to(root / "venv", target_is_directory=True)
            for name in ("lsf_job.sh", "lsf_job.py", "records.py", "probes.py"):
                shutil.copyfile(str(HOST_SCRIPTS / name), str(control / name))
            reason = "submission_unconfirmed"
            job = " ".join(shlex.quote(str(arg)) for arg in ("bash", control / "lsf_job.sh", root, run.name))
            bsub = run_text([
                "bsub", "-q", "gpu", "-gpu", "num=1:mode=exclusive_process:j_exclusive=yes",
                "-n", str(args.cpus), "-R", f"span[hosts=1] rusage[mem={args.mem}]",
                "-J", "tl-" + run.name, "-o", str(record / "lsf.%J.out"), "-e", str(record / "lsf.%J.err"),
                job,
            ], timeout=30, env=dict(os.environ, LC_ALL="C"))
            match = re.search(r"\bJob <([0-9]+)>", bsub.stdout)
            if bsub.returncode or not match:
                raise ValueError("bsub did not confirm an LSF job ID; inspect bjobs before retrying")
            status["lsf_job_id"] = match[1]
        except (OSError, ValueError, subprocess.SubprocessError):
            transition(status, "failed", utc_now(), reason=reason, exit_code=1)
            write_json(status_path, status)
            print(f"run {run.name} failed: {reason}", file=sys.stderr)
            raise
        seed_drive(root, record, status)
        write_json(status_path, status)
    print(json.dumps({"run_id": run.name, "lsf_job_id": status["lsf_job_id"],
                      "drive_record": status["drive_record"],
                      "record_synced_at": status["record_synced_at"]}))


def cleanup(root, run_id):
    run = root / "runs" / run_id
    if not run.is_dir() or run.resolve() != run:
        raise ValueError("run directory was not found")
    with lease(run / ".lock"):
        status = (run / "record/status.json").read_bytes()
        value = json.loads(status)
        if value["state"] not in TERMINAL or not value["record_synced_at"]:
            raise ValueError("cleanup requires a terminal record saved to Drive")
        # The terminal JSON is published after the final record files.
        remote = subprocess.check_output(
            rclone_args(root, "cat", drive_uri(value["drive_record"] + "/status.json")),
            stderr=subprocess.DEVNULL, timeout=15,
        )
        if remote != status:
            raise ValueError("Drive has no matching terminal record")
        if (run / "src").exists():
            git(root / "checkout", "worktree", "remove", "--force", str(run / "src"))
    print(json.dumps({"run_id": run_id, "source_removed": True}))


def _matching(pattern):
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


def _drive_path(value, prefixes, min_parts):
    parts = value.split("/")
    if (len(parts) < min_parts or parts[0] not in prefixes
            or any(not LABEL.fullmatch(part) or part in {".", ".."} for part in parts)):
        raise argparse.ArgumentTypeError("use a Drive-root-relative path with named segments")
    return value


def _parser():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action")
    add = commands.add_parser("submit", help="submit a detached run to LSF")
    add.add_argument("--session", required=True, type=_matching(LABEL))
    add.add_argument("--commit", required=True, type=_matching(SHA))
    add.add_argument("--branch", type=_matching(re.compile(r"[A-Za-z0-9_][A-Za-z0-9_/.-]*")))
    add.add_argument("--provider", type=_matching(LABEL))
    add.add_argument("--issue", type=int)
    add.add_argument("--resume-of", type=_matching(RUN_ID))
    add.add_argument("--cpus", type=int, choices=range(1, 17), default=8)
    add.add_argument("--mem", type=_quantity(r"([1-9][0-9]*)([MG])", {"M": 1, "G": 1024}), default=65536)
    add.add_argument("--gpu-wait", type=_quantity(r"([0-9]+)([smh])", {"s": 1, "m": 60, "h": 3600}), default=900)
    add.add_argument("--input", action="append", type=lambda p: _drive_path(p, {"data", "ckpt"}, 2), default=[])
    add.add_argument("--outputs", type=lambda p: _drive_path(p, {"outputs"}, 4))
    add.add_argument("command", nargs=argparse.REMAINDER)
    commands.add_parser("cleanup").add_argument("run_id", type=_matching(RUN_ID))
    return parser


def main():
    parser = _parser()
    args = parser.parse_args()
    if args.action == "submit":
        if len(args.command) < 2 or args.command[0] != "--" or not args.command[1]:
            parser.error("provide a command after --")
        args.command = args.command[1:]
        if args.issue is not None and args.issue <= 0:
            parser.error("--issue must be positive")
        inputs = sorted(args.input)
        for i, path in enumerate(inputs[1:], 1):
            if any(path == previous or path.startswith(previous + "/") for previous in inputs[:i]):
                parser.error("input paths must not overlap")
    root = host_root()
    try:
        require_private_root(root)
        if args.action == "submit":
            with lease(root / ".bootstrap.lock", shared=True):
                submit(root, args)
        elif args.action == "cleanup":
            cleanup(root, args.run_id)
        else:
            parser.error("select a command")
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        if isinstance(exc, subprocess.CalledProcessError):
            # Git and rclone may include host identities or private config in diagnostics.
            detail = "{} exited {}".format(exc.cmd[0] if exc.cmd[0] == "git" else "rclone", exc.returncode)
        elif isinstance(exc, OSError):
            detail = exc.strerror
        elif isinstance(exc, subprocess.TimeoutExpired):
            detail = "a setup command timed out"
        else:
            detail = str(exc)
        print("meiji-ia: " + str(detail), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
