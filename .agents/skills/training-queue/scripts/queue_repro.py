#!/usr/bin/env python3
"""Keep what a queued job ran, and remove large outputs of old jobs (stdlib only).

``capture`` runs inside a job, before its command. A job that cannot be recorded
does not start. ``prune`` is a manual cleanup of ``repro/``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

# The helper beside this file locates the shared module. An isolated Python
# (-I) does not look there by itself.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_history import now_ns, queue_records, regular  # noqa: E402

MIB = 2**20
UNTRACKED_FILE_LIMIT, UNTRACKED_TOTAL_LIMIT = 2 * MIB, 10 * MIB
COMMAND_MARKER = "# --- original training command ---"
# Always kept: they restore the run, or tell where its results went.
RECORD_FILES = frozenset(
    (
        "run.json",
        "repro.sh",
        "uncommitted.patch",
        "git_status.txt",
        "untracked.json",
        "untracked.tar.gz",
        "output_dir.txt",
        "pruned.json",
    )
)
LARGE_OUTPUT = MIB
DAY_NS = 24 * 60 * 60 * 10**9


class ReproError(Exception):
    """The run cannot be recorded, or the request cannot be carried out."""


def write_json(path: Path, value: object) -> None:
    text = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8", errors="surrogateescape")
    temporary.replace(path)


def git(*arguments: str, cwd: Path) -> bytes:
    result = subprocess.run(
        ["git", *arguments],
        cwd=cwd,
        env={**os.environ, "LC_ALL": "C"},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise ReproError(
            f"git {arguments[0]}: {result.stderr.decode(errors='replace').strip()}"
        )
    return result.stdout


def git_text(*arguments: str, cwd: Path) -> str:
    return git(*arguments, cwd=cwd).decode().strip()


@dataclass(frozen=True)
class Checkout:
    root: Path
    inside: str  # the job's directory below the root
    main: Path  # outlives a linked worktree
    commit: str
    branch: str
    remote: str


def find_checkout(cwd: Path) -> Checkout | None:
    """The checkout around ``cwd``; ``None`` only when there is none at all."""
    try:
        root = Path(git_text("rev-parse", "--show-toplevel", cwd=cwd))
    except ReproError as error:
        # A broken or inaccessible checkout reports something else.
        if "not a git repository (or any" in str(error):
            return None
        raise
    common = Path(
        git_text("rev-parse", "--path-format=absolute", "--git-common-dir", cwd=cwd)
    )
    remotes = git_text("remote", cwd=cwd).splitlines()
    remote = (
        git_text("remote", "get-url", "origin", cwd=cwd) if "origin" in remotes else ""
    )
    return Checkout(
        root,
        git_text("rev-parse", "--show-prefix", cwd=cwd),
        common.parent if common.name == ".git" else root,
        git_text("rev-parse", "--verify", "HEAD", cwd=cwd),
        git_text("rev-parse", "--abbrev-ref", "HEAD", cwd=cwd),
        # run.json is copied into the public knowledge records.
        re.sub(r"(?<=://)[^/@]+@", "", remote),
    )


def credential_name(name: str) -> bool:
    """Whether a file looks like a secret; code such as tokenizer.py does not."""
    return any(
        part == ".env"
        or part.startswith(".env.")
        or part in (".secrets", ".ssh", "id_rsa", "id_ed25519")
        or part.endswith((".pem", ".key", ".p12", ".pfx"))
        or (
            not part.endswith((".py", ".sh", ".md"))
            and re.search(r"(^|[_.-])(credentials?|secrets?|tokens?)([_.-]|$)", part)
        )
        for part in PurePosixPath(name.lower()).parts
    )


def save_untracked(root: Path, directory: Path) -> tuple[list[Any], list[Any]]:
    """Archive small untracked files; return what was and was not saved."""
    names = [
        os.fsdecode(name)
        for name in git(
            "ls-files", "--others", "--exclude-standard", "-z", cwd=root
        ).split(b"\0")
        if name
    ]
    saved: list[Any] = []
    unsaved: list[Any] = []
    candidates: list[tuple[int, str]] = []
    for name in names:
        # The checkout is in use: a file can disappear at any time.
        if name.endswith("/"):
            unsaved.append(dict(path=name, reason="nested repository"))
        elif credential_name(name):
            unsaved.append(dict(path=name, reason="named like a credential"))
        elif os.path.lexists(root / name):
            candidates.append(((root / name).lstat().st_size, name))
    total = 0
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as stream:
        for size, name in sorted(candidates):
            if size > UNTRACKED_FILE_LIMIT or total + size > UNTRACKED_TOTAL_LIMIT:
                unsaved.append(dict(path=name, reason=f"too large ({size} bytes)"))
                continue
            try:
                entry = stream.gettarinfo(str(root / name), arcname=name)
                content = (root / name).read_bytes() if entry.isfile() else b""
            except FileNotFoundError:
                continue
            entry.size = len(content)
            stream.addfile(entry, io.BytesIO(content))
            saved.append(dict(path=name, size_bytes=len(content)))
            total += len(content)
    archive = directory / "untracked.tar.gz"
    archive.unlink(missing_ok=True)
    if saved:
        archive.write_bytes(buffer.getvalue())
    return saved, unsaved


def changed_submodules(root: Path) -> list[Any]:
    """Submodules whose state differs from the commit that the run is based on."""
    changed = []
    for entry in git("status", "--porcelain=v2", "-z", cwd=root).split(b"\0"):
        fields = os.fsdecode(entry).split(" ", 8)
        if len(fields) == 9 and fields[0] == "1" and fields[2].startswith("S"):
            changed.append(dict(path=fields[8], reason="submodule with local changes"))
    return changed


def restore_script(
    run: dict[str, Any], checkout: Checkout | None, untracked: dict[str, Any]
) -> str:
    """repro.sh: rebuild the code of this run beside the other worktrees."""
    commit = run["commit"]
    origin = " ".join(
        f"{key}={' '.join(str(run[key]).split())}"
        for key in (
            "name",
            "provider",
            "session",
            "issue",
            "resource",
            "logical_gpu_slot",
        )
    )
    lines = [
        "#!/usr/bin/env bash",
        f"# Generated by the training queue. {origin}",
        "#",
        "# Without options: restore the code in a worktree of its own and stop there.",
        "#   --run                run the command in the restored worktree, outside the queue",
        "#   --without-untracked  restore although the untracked files are not available",
        "# TENNIS_REPO selects another clone, TENNIS_REPRO_WORKTREE another destination.",
        "set -euo pipefail",
        f"export TENNIS_GPU_RESOURCE={shlex.quote(run['resource'])}",
        f"export TENNIS_GPU_SLOT={shlex.quote(run['logical_gpu_slot'])}",
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
        'fail() { echo "[repro] $1" >&2; exit 1; }',
        "run=0 untracked=1",
        'for option in "$@"; do',
        '  case "$option" in',
        "    --run) run=1 ;;",
        "    --without-untracked) untracked=0 ;;",
        '    *) fail "unknown option: $option" ;;',
        "  esac",
        "done",
    ]
    if checkout is None:
        lines += [
            f"cd {shlex.quote(run['cwd'])}",
            'if [ "$run" -eq 0 ]; then',
            '  echo "[repro] this run used no Git checkout; its code was not recorded"',
        ]
    else:
        digest = hashlib.sha256(run["run_id"].encode()).hexdigest()[:8]
        worktree = f".claude/worktrees/repro-{run['name'][:40]}-{digest}"
        saved, unsaved = untracked["saved"], untracked["unsaved"]
        lines += [
            f'REPO="${{TENNIS_REPO:-{shlex.quote(str(checkout.main))}}}"',
            f'WORKTREE="${{TENNIS_REPRO_WORKTREE:-$REPO/{worktree}}}"',
            'if [ -e "$WORKTREE" ]; then',
            '  [ "$run" -eq 1 ] || fail "already exists: $WORKTREE"',
            f'  [ "$(git -C "$WORKTREE" rev-parse HEAD)" = {commit} ] || fail "not a restored copy of this run: $WORKTREE"',
            "else",
        ]
        if saved:
            lines += [
                '  if [ "$untracked" -eq 1 ] && [ ! -f "$SCRIPT_DIR/untracked.tar.gz" ]; then',
                f'    fail "this copy of the record lacks the {len(saved)} untracked files of the run; see git_status.txt, or pass --without-untracked"',
                "  fi",
            ]
        lines += [
            f'  git -C "$REPO" worktree add --detach "$WORKTREE" {commit}',
            # Everything or nothing: a rerun must not find half of the code.
            '  trap \'git -C "$REPO" worktree remove --force "$WORKTREE"\' EXIT',
        ]
        if run["patch_bytes"]:
            lines.append(
                '  git -C "$WORKTREE" apply --binary "$SCRIPT_DIR/uncommitted.patch"'
            )
        if saved:
            lines.append(
                '  if [ "$untracked" -eq 1 ]; then tar -xzf "$SCRIPT_DIR/untracked.tar.gz" -C "$WORKTREE"; fi'
            )
        lines += [
            "  trap - EXIT",
            f'  echo "[repro] restored {commit[:12]} in $WORKTREE"',
            *(
                "  echo "
                + shlex.quote(
                    f"[repro] not recorded: {item['path']} ({item['reason']})"
                )
                for item in unsaved
            ),
            "fi",
            f'cd "$WORKTREE"/{shlex.quote(checkout.inside)}',
            'if [ "$run" -eq 0 ]; then',
            '  echo "[repro] next: prepare its shared inputs (.agents/ops/storage_tier/README.md, Worktrees and service)"',
            '  echo "[repro] then queue the last lines of $SCRIPT_DIR/repro.sh from $PWD, or run it with --run"',
        ]
    lines += ["  exit 0", "fi", "# The job ran with the default shell options."]
    lines += ["set +eu +o pipefail", COMMAND_MARKER, run["command"], ""]
    return "\n".join(lines)


def capture(arguments: Sequence[str]) -> None:
    parser = argparse.ArgumentParser(prog="__capture-repro", allow_abbrev=False)
    parser.add_argument("--dir", type=Path, required=True)
    for name in ("name", "provider", "session", "issue", "cmd"):
        parser.add_argument(f"--{name}", default="")
    parser.add_argument(
        "--resource", default=os.environ.get("TENNIS_GPU_RESOURCE", "all")
    )
    parser.add_argument("--slot", default=os.environ.get("TENNIS_GPU_SLOT", "all"))
    parser.add_argument("--after", action="append", default=[])
    # Every option takes one value, which may itself begin with a dash.
    args = parser.parse_args(
        [
            f"{option}={value}"
            for option, value in zip(arguments[::2], arguments[1::2], strict=True)
        ]
    )
    if args.resource not in ("half", "all"):
        raise ReproError(f"invalid GPU resource: {args.resource}")
    directory: Path = args.dir
    for job in args.after:
        # The worker waited for these jobs, unless it predates --after.
        completion = queue_records.read_completion(directory.parents[1], job)
        if completion is None or completion["state"] != "done":
            raise ReproError(f"prerequisite has not succeeded: {job}")
    directory.mkdir(parents=True, exist_ok=True)
    logical = os.environ.get("PWD", "")
    cwd = Path(logical if logical and os.path.samefile(logical, ".") else os.getcwd())
    checkout = find_checkout(cwd)
    patch, status = directory / "uncommitted.patch", directory / "git_status.txt"
    untracked: dict[str, Any] = {"saved": [], "unsaved": []}
    if checkout is None:
        patch.write_bytes(b"")
    else:
        # Fixed options: personal settings must not make the patch unusable.
        form = (
            "--no-ext-diff --no-textconv --no-color --no-relative --src-prefix=a/ "
            "--dst-prefix=b/ --binary --full-index --ignore-submodules=dirty"
        )
        patch.write_bytes(git("diff", *form.split(), "HEAD", cwd=checkout.root))
        status.write_bytes(git("status", "--porcelain", cwd=checkout.root))
        saved, unsaved = save_untracked(checkout.root, directory)
        untracked = {
            "saved": saved,
            "unsaved": [*unsaved, *changed_submodules(checkout.root)],
        }
    write_json(directory / "untracked.json", untracked)
    run = {
        "run_id": directory.name,
        "name": args.name,
        "command": args.cmd,
        "provider": args.provider,
        "session": args.session,
        "issue": args.issue,
        "resource": args.resource,
        "logical_gpu_slot": args.slot,
        "after": args.after,
        "commit": checkout.commit if checkout else "",
        "branch": checkout.branch if checkout else "",
        "remote": checkout.remote if checkout else "",
        "cwd": str(cwd),
        "repo_root": str(checkout.root if checkout else cwd),
        "patch_bytes": patch.stat().st_size,
        "untracked_files": len(untracked["saved"]),
        "unsaved_files": len(untracked["unsaved"]),
        "captured_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    script = directory / "repro.sh"
    script.write_text(
        restore_script(run, checkout, untracked),
        encoding="utf-8",
        errors="surrogateescape",
    )
    script.chmod(0o755)
    # Written last: a bundle with this file is complete.
    write_json(directory / "run.json", run)
    print(
        f"[capture-repro] wrote {directory} (commit={run['commit'][:12]} "
        f"untracked={run['untracked_files']} not-recorded={run['unsaved_files']})"
    )


@dataclass
class Bundle:
    directory: Path
    outputs: list[tuple[Path, int]]
    age_days: float | None
    kept: str | None = None

    @property
    def size(self) -> int:
        return sum(size for _, size in self.outputs)


def cited_runs(repository: Path, runs: Sequence[str]) -> set[str]:
    """Runs named by the knowledge records of any worktree of the repository."""
    if not runs:
        return set()
    names = re.compile("|".join(map(re.escape, runs)).encode())
    # Worktrees share most of their records. Search those of one commit, and in
    # each worktree only what differs from it.
    base = git_text("rev-parse", "HEAD", cwd=repository)
    search = subprocess.run(
        ["git", "grep", "-hoFI", "-f", "-", base, "--", "knowledge"],
        cwd=repository,
        input="".join(f"{run}\n" for run in runs).encode(),
        capture_output=True,
        check=False,
    )
    # 1 means that nothing matched.
    if search.returncode not in (0, 1):
        raise ReproError(
            f"cannot search knowledge/: {search.stderr.decode(errors='replace')}"
        )
    found = set(search.stdout.splitlines())
    differing = f"diff --name-only --no-renames --diff-filter=d -z {base} -- knowledge"
    unrecorded = "ls-files --others --exclude-standard -z -- knowledge"
    for entry in git("worktree", "list", "--porcelain", "-z", cwd=repository).split(
        b"\0"
    ):
        root = Path(os.fsdecode(entry.removeprefix(b"worktree ")))
        if not entry.startswith(b"worktree ") or not (root / "knowledge").is_dir():
            continue
        for command in (differing, unrecorded):
            for name in git(*command.split(), cwd=root).split(b"\0"):
                path = root / os.fsdecode(name)
                if name and path.is_file():
                    found.update(names.findall(path.read_bytes()))
    return {run.decode() for run in found}


def possibly_last_copy(directory: Path) -> str | None:
    """Why the outputs of a run might not be remade from its checkpoints."""
    pointer = directory / "output_dir.txt"
    if not regular(pointer):
        return "the place of its checkpoints is unknown"
    output = Path(pointer.read_text().strip())
    if not output.is_absolute() or not any(output.glob("*.ckpt")):
        return "its checkpoints are gone"
    return None


def prune(queue: Path, arguments: Sequence[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="training_queue.sh prune-repro",
        description="List large outputs kept for old jobs. The files that restore a run are always kept.",
    )
    parser.add_argument("--older-than", type=float, default=30, metavar="DAYS")
    parser.add_argument("--min-size", type=float, default=50, metavar="MIB")
    parser.add_argument(
        "--job",
        action="append",
        default=[],
        help="select this run whatever its age and size, even as the last copy; repeatable",
    )
    parser.add_argument(
        "--delete", action="store_true", help="delete what the list selects"
    )
    args = parser.parse_args(arguments)
    named = {job.removesuffix(".job") for job in args.job}
    try:
        checkout = find_checkout(Path(__file__).resolve().parent)
    except ReproError as error:
        raise ReproError(f"cannot find the knowledge records: {error}") from error
    if checkout is None:
        raise ReproError("knowledge records protect runs; use the queue of a checkout")
    bundles = []
    now = now_ns()
    for directory in sorted((queue / "repro").iterdir()):
        if directory.is_symlink() or not directory.is_dir():
            continue
        outputs = [
            (path, path.lstat().st_size)
            for path in sorted(directory.rglob("*"))
            if path.relative_to(directory).as_posix() not in RECORD_FILES
            and not path.is_symlink()
            and path.is_file()
            and path.lstat().st_size > LARGE_OUTPUT
        ]
        registered = queue_records.registered_at_ns(f"{directory.name}.job")
        age = (now - registered) / DAY_NS if registered else None
        bundle = Bundle(directory, outputs, age)
        if directory.name in named or bundle.size >= args.min_size * MIB:
            bundles.append(bundle)
    if unknown := named - {bundle.directory.name for bundle in bundles}:
        raise ReproError(f"no such run: {', '.join(sorted(unknown))}")
    cited = cited_runs(checkout.main, [bundle.directory.name for bundle in bundles])
    for bundle in bundles:
        name = bundle.directory.name
        if any(
            (queue / state / f"{name}.job").exists() for state in ("jobs", "running")
        ):
            bundle.kept = "active job"
        elif name in cited:
            bundle.kept = "named in knowledge/"
        elif not bundle.outputs:
            bundle.kept = "no large outputs"
        elif name in named:
            continue
        elif bundle.age_days is None:
            bundle.kept = "unknown age"
        elif bundle.age_days <= args.older_than:
            bundle.kept = f"not older than {args.older_than:g} days"
        elif doubt := possibly_last_copy(bundle.directory):
            bundle.kept = f"perhaps the last copy: {doubt}; select it with --job"
    freed = 0
    for bundle in sorted(bundles, key=lambda bundle: bundle.size, reverse=True):
        days = "?" if bundle.age_days is None else f"{bundle.age_days:.0f}"
        action = (
            f"keep ({bundle.kept})"
            if bundle.kept
            else "delete"
            if args.delete
            else "would delete"
        )
        print(
            f"{bundle.size / MIB:9.1f} MiB  {days:>4} days  {action}  {bundle.directory.name}"
        )
        if bundle.kept:
            continue
        if args.delete:
            delete_outputs(bundle)
        freed += bundle.size
    print(
        f"{'deleted' if args.delete else 'deletable'}: {freed / MIB:.1f} MiB"
        + ("" if args.delete else "; add --delete to delete these outputs")
    )


def delete_outputs(bundle: Bundle) -> None:
    """Record every file before deleting it."""
    record_path = bundle.directory / "pruned.json"
    previous = json.loads(record_path.read_bytes()) if regular(record_path) else []
    records = []
    for path, size in bundle.outputs:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        records.append(
            dict(
                path=path.relative_to(bundle.directory).as_posix(),
                size_bytes=size,
                sha256=digest,
                deleted_at=datetime.now(UTC).isoformat(timespec="seconds"),
                reason="prune-repro",
            )
        )
    write_json(record_path, [*previous, *records])
    for path, _ in bundle.outputs:
        path.unlink()


def main(arguments: Sequence[str]) -> int:
    try:
        if arguments[0] == "capture":
            capture(arguments[1:])
        else:
            prune(Path(arguments[1]), arguments[2:])
    except (ReproError, OSError, ValueError) as error:
        if arguments[0] == "capture":
            # The completion record keeps this line as the reason.
            print(
                f"[queue] not started: cannot record the run: {error}", file=sys.stderr
            )
        else:
            print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
