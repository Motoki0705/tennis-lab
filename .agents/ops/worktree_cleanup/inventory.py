"""Git registrations, statx birth time, and scope checks without following links."""

from __future__ import annotations

import ctypes
import errno
import hashlib
import os
import stat
import struct
import subprocess
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any

from lib.git_environment import git_environment

from .removal import empty_directory, grant_owner_access
from .storage import CleanupError

TOKEN_FILE = "tennis-lab-expiry-id"
# Where Git keeps the changes an unfinished rebase or merge set aside.
AUTOSTASHES = ("rebase-merge/autostash", "rebase-apply/autostash", "MERGE_AUTOSTASH")


class QuarantineConflict(CleanupError):
    """A rename moved a successor instead of the pinned source directory."""


def run_git(
    repo: Path, *arguments: str, timeout: float = 60
) -> subprocess.CompletedProcess[bytes]:
    try:
        proc = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(repo), *arguments],
            env=git_environment(),
            capture_output=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise CleanupError(f"git {arguments[0]} timed out after {timeout}s") from exc
    if proc.returncode:
        raise CleanupError(
            f"git {' '.join(arguments)}: {proc.stderr.decode(errors='replace').strip()}"
        )
    return proc


def git(repo: Path, *arguments: str, timeout: float = 60) -> str:
    return run_git(repo, *arguments, timeout=timeout).stdout.decode(
        errors="surrogateescape"
    )


def main_checkout(cwd: Path) -> tuple[Path, Path]:
    common = Path(
        git(cwd, "rev-parse", "--path-format=absolute", "--git-common-dir").strip()
    ).resolve(strict=True)
    first = git(cwd, "worktree", "list", "--porcelain", "-z").split("\0", 1)[0]
    if not first.startswith("worktree ") or common.is_symlink():
        raise CleanupError("cannot identify main checkout")
    repo = Path(first.removeprefix("worktree ")).resolve(strict=True)
    if git(repo, "rev-parse", "--is-bare-repository").strip() != "false":
        raise CleanupError("a main checkout is required")
    return repo, common


def birth_time(fd: int) -> int | None:
    """Linux statx ABI: btime is the timestamp at offset 0x50 in linux/stat.h.

    AT_EMPTY_PATH pins the queried directory to the open descriptor. Unsupported
    libc/kernel/filesystem is the only fallback; I/O and permission errors fail.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    call = getattr(libc, "statx", None)
    if call is None:
        return None
    call.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_void_p,
    ]
    call.restype = ctypes.c_int
    buffer = ctypes.create_string_buffer(256)
    if call(fd, b"", 0x1000, 0x800, buffer) != 0:
        code = ctypes.get_errno()
        if code in {errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL}:
            return None
        raise OSError(code, os.strerror(code))
    mask = struct.unpack_from("=I", buffer, 0)[0]
    if not mask & 0x800:
        return None
    seconds, nanos = struct.unpack_from("=qI", buffer, 0x50)
    if seconds < 0 or not 0 <= nanos < 10**9:
        raise CleanupError("invalid statx birth time")
    return int(seconds) * 10**9 + int(nanos)


class _Statfs(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_long),
        ("block_size", ctypes.c_long),
        ("counts", ctypes.c_ulong * 5),
        ("fsid", ctypes.c_uint32 * 2),
        ("name_length", ctypes.c_long),
        ("fragment_size", ctypes.c_long),
        ("flags", ctypes.c_long),
        ("spare", ctypes.c_long * 4),
    ]


def filesystem_id(fd: int) -> str:
    """Read ext4's UUID-derived f_fsid from the pinned descriptor.

    WSL drvfs/9p can return the same fsid for independent Windows volumes.
    Filesystems without a known persistent ID must fail explicitly.
    """
    call = getattr(ctypes.CDLL(None, use_errno=True), "fstatfs", None)
    if call is None:
        raise CleanupError("fstatfs is required for persistent filesystem identity")
    call.argtypes = [ctypes.c_int, ctypes.POINTER(_Statfs)]
    call.restype = ctypes.c_int
    result = _Statfs()
    if call(fd, ctypes.byref(result)):
        code = ctypes.get_errno()
        raise OSError(code, "cannot read persistent filesystem identity")
    if result.kind != 0xEF53 or not any(result.fsid):
        raise CleanupError(
            f"persistent filesystem identity unavailable: type={result.kind:#x}; "
            "a UUID-derived ext4 f_fsid is required (drvfs/9p is unsupported)"
        )
    return f"ext4-fsid:{result.fsid[0]:08x}{result.fsid[1]:08x}"


def identity(path: Path, *, birth: bool = True) -> dict[str, Any]:
    fd = open_directory(path)
    try:
        return opened_identity(fd, birth=birth)
    finally:
        os.close(fd)


def opened_identity(fd: int, *, birth: bool = True) -> dict[str, Any]:
    st = os.fstat(fd)
    result: dict[str, Any] = {"filesystem_id": filesystem_id(fd), "inode": st.st_ino}
    if birth:
        result["birth_time_ns"] = birth_time(fd)
    return result


def registration_id(admin: Path, ident: dict[str, Any]) -> str:
    return hashlib.sha256(
        f"{admin}:{ident['filesystem_id']}:{ident['inode']}:{ident.get('birth_time_ns')}:{ident.get('token')}".encode()
    ).hexdigest()


def open_directory(path: Path) -> int:
    """Open every absolute path component with O_NOFOLLOW, including ancestors."""
    if not path.is_absolute() or ".." in path.parts:
        raise CleanupError("an absolute directory without '..' is required")
    fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in path.parts[1:]:
            next_fd = os.open(
                part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd
            )
            os.close(fd)
            fd = next_fd
        return fd
    except BaseException:
        os.close(fd)
        raise


def read_at(fd: int, name: str) -> str:
    item = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    with os.fdopen(item, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise CleanupError(f"administrative file is not regular: {name}")
        value = stream.read(65537)
    if len(value) > 65536:
        raise CleanupError(f"administrative file is too large: {name}")
    return value.decode(errors="surrogateescape")


def admin_identity(fd: int, *, create: bool = False) -> dict[str, Any]:
    result = opened_identity(fd, birth=True)
    try:
        token = read_at(fd, TOKEN_FILE)
    except FileNotFoundError:
        if not create:
            return {**result, "token": None}
        # Publish a complete write-once token. A crash before link leaves only
        # an unreferenced temp file; a crash after link retains the same token.
        token = uuid.uuid4().hex
        temporary = ".expiry-id-" + uuid.uuid4().hex
        item = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=fd,
        )
        try:
            with os.fdopen(item, "w") as stream:
                stream.write(token)
                stream.flush()
                os.fsync(stream.fileno())
            with suppress(FileExistsError):
                os.link(
                    temporary,
                    TOKEN_FILE,
                    src_dir_fd=fd,
                    dst_dir_fd=fd,
                    follow_symlinks=False,
                )
        finally:
            os.unlink(temporary, dir_fd=fd)
            os.fsync(fd)
        token = read_at(fd, TOKEN_FILE)
    if len(token) != 32 or any(c not in "0123456789abcdef" for c in token):
        raise CleanupError("invalid worktree administration generation token")
    return {**result, "token": token}


def rename_no_replace(source_fd: int, source: str, target_fd: int, target: str) -> None:
    call = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if call is None:
        raise CleanupError("libc renameat2 is required for safe quarantine")
    call.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    call.restype = ctypes.c_int
    if call(source_fd, os.fsencode(source), target_fd, os.fsencode(target), 1):
        raise OSError(ctypes.get_errno(), "cannot rename worktree without replacement")


def quarantine_tree(path: Path, destination: Path, expected: dict[str, Any]) -> None:
    if expected.get("birth_time_ns") is None:
        raise CleanupError("worktree directory birth time is unavailable")
    source_fd = open_directory(path.parent)
    try:
        target_fd = open_directory(destination.parent)
        try:
            # Pin the leaf too: its inode cannot be recycled across rename.
            leaf = os.open(
                path.name,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=source_fd,
            )
            try:
                if opened_identity(leaf) != expected:
                    raise CleanupError("worktree identity changed before quarantine")
                rename_no_replace(source_fd, path.name, target_fd, destination.name)
                os.fsync(source_fd)
                os.fsync(target_fd)
                try:
                    moved = identity(destination)
                except (OSError, CleanupError) as exc:
                    raise QuarantineConflict(
                        "quarantine moved a replacement entry"
                    ) from exc
                if moved != opened_identity(leaf):
                    raise QuarantineConflict("quarantine moved a replacement worktree")
            finally:
                os.close(leaf)
        finally:
            os.close(target_fd)
    finally:
        os.close(source_fd)


def restore_quarantine(path: Path, destination: Path) -> None:
    """Restore a mis-moved successor, without ever overwriting an occupied path."""
    source = open_directory(destination.parent)
    try:
        target = open_directory(path.parent)
        try:
            leaf = os.open(destination.name, os.O_PATH | os.O_NOFOLLOW, dir_fd=source)
            try:
                expected = opened_identity(leaf)
                mode = os.fstat(leaf).st_mode
                rename_no_replace(source, destination.name, target, path.name)
                os.fsync(source)
                os.fsync(target)
                check = os.open(path.name, os.O_PATH | os.O_NOFOLLOW, dir_fd=target)
                try:
                    if (
                        opened_identity(check) != expected
                        or os.fstat(check).st_mode != mode
                    ):
                        raise CleanupError(
                            "replacement changed during quarantine recovery"
                        )
                finally:
                    os.close(check)
            finally:
                os.close(leaf)
        finally:
            os.close(target)
    finally:
        os.close(source)


def same_registration(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return (
        left.get("filesystem_id") == right.get("filesystem_id")
        and left.get("filesystem_id") is not None
        and left["inode"] == right["inode"]
        and left.get("token") == right.get("token")
        and (
            left.get("birth_time_ns") is None
            or right.get("birth_time_ns") is None
            or left["birth_time_ns"] == right["birth_time_ns"]
        )
    )


def scope_error(repo: Path, path: Path) -> str | None:
    root = repo / ".claude/worktrees"
    if (
        not path.is_absolute()
        or path == root
        or not path.is_relative_to(root)
        or ".." in path.parts
    ):
        return "outside main checkout .claude/worktrees"
    for part in (path, *path.parents):
        if part == repo:
            break
        if part.is_symlink():
            return f"symlink in worktree path: {part}"
    if path.exists() and not path.is_dir():
        return "worktree path is not a directory"
    return None


def registrations(repo: Path, common: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for chunk in git(repo, "worktree", "list", "--porcelain", "-z").split("\0\0"):
        if not chunk:
            continue
        fields = dict(field.partition(" ")[::2] for field in chunk.split("\0") if field)
        if "worktree" not in fields:
            raise CleanupError("invalid git worktree list output")
        path = Path(fields["worktree"])
        if path == repo:
            continue
        records.append(
            {
                "path": str(path),
                "head": fields.get("HEAD"),
                "branch": fields.get("branch"),
                "locked": "locked" in fields,
                "assignment_lock": fields.get("locked") == "agent-workflows",
                "scope_error": scope_error(repo, path),
            }
        )
    admins = common / "worktrees"
    if not admins.exists():
        return records
    mapping: dict[str, Path] = {}
    for admin in admins.iterdir():
        if admin.is_symlink() or not admin.is_dir():
            raise CleanupError(f"invalid worktree administration directory: {admin}")
        descriptor = open_directory(admin)
        try:
            try:
                raw = read_at(descriptor, "gitdir").rstrip("\n")
            except FileNotFoundError:
                continue
        finally:
            os.close(descriptor)
        gitfile = Path(os.path.abspath(admin / raw))
        if gitfile.name != ".git":
            raise CleanupError(f"unexpected gitdir: {admin}")
        if str(gitfile.parent) in mapping:
            raise CleanupError("duplicate worktree administrative paths")
        mapping[str(gitfile.parent)] = admin
    for row in records:
        item = mapping.get(row["path"])
        if item is None:
            raise CleanupError(f"no administrative directory for {row['path']}")
        admin = item
        path = Path(row["path"])
        descriptor = open_directory(admin)
        leaf: int | None = None
        try:
            raw = read_at(descriptor, "gitdir").rstrip("\n")
            if Path(os.path.abspath(admin / raw)) != path / ".git":
                raise CleanupError(
                    "worktree administrative mapping changed during scan"
                )
            # Registration markers belong to Git's admin directory, independent
            # of the XDG_STATE_HOME chosen by either the lead or the timer.
            try:
                os.stat(
                    "agent-workflows.active", dir_fd=descriptor, follow_symlinks=False
                )
            except FileNotFoundError:
                pass
            else:
                row["assignment_lock"] = True
            ident = admin_identity(descriptor, create=row["scope_error"] is None)
            directory_identity = None
            if not row["scope_error"] and path.exists():
                leaf = open_directory(path)
                directory_identity = opened_identity(leaf)
                # The pinned admin and root must belong to the same snapshot.
                if (path / ".git").exists():
                    link = read_at(leaf, ".git").strip()
                    if (
                        not link.startswith("gitdir: ")
                        or Path(os.path.abspath(path / link.removeprefix("gitdir: ")))
                        != admin
                    ):
                        raise CleanupError(
                            "worktree root refers to another registration"
                        )
            check = open_directory(admin)
            try:
                if admin_identity(check) != ident:
                    raise CleanupError("administrative generation changed during scan")
            finally:
                os.close(check)
            if leaf is not None and identity(path) != directory_identity:
                raise CleanupError("worktree root changed during scan")
            row.update(
                admin=str(admin),
                admin_identity=ident,
                id=registration_id(admin, ident),
                directory_identity=directory_identity,
            )
        finally:
            if leaf is not None:
                os.close(leaf)
            os.close(descriptor)
    return records


def _require_nothing_hidden(root: Path, status: list[str], warnings: bytes) -> None:
    """Refuse a clean ``git status`` that did not look everywhere outside ignored.

    Git warns about a directory it cannot read, then omits the work inside. It
    does not even warn about a nested repository whose .git it cannot use, and
    this runs only when no nested repository was reported. Removal would open
    such directories, so neither is proof that nothing would be lost.
    """
    if warnings:
        raise CleanupError(f"git status: {warnings.decode(errors='replace').strip()}")
    ignored = {entry[3:].rstrip("/") for entry in status if entry.startswith("!! ")}
    pending = [""]
    while pending:
        parent = pending.pop()
        try:
            with os.scandir(root / parent) as entries:
                names = [e.name for e in entries if e.is_dir(follow_symlinks=False)]
        except FileNotFoundError:
            continue
        for name in names:
            path = os.path.join(parent, name)
            if name == ".git":
                raise CleanupError(f"Git does not recognize the repository in {path!r}")
            if path not in ignored:
                pending.append(path)


def changes(path: Path, error: str | None, admin: Path) -> dict[str, Any]:
    """Describe local contents. ``unsaved`` names what a removal would lose for good.

    Ignored files (shared links, caches) count as discarded but not as unsaved.
    Commits on a branch survive removal, so only commits that no ref reaches count.
    A missing directory can still hold such commits in its registration.
    """
    found: dict[str, Any] = {
        "discarded_changes": None,
        "unsaved": None,
        "changes_error": error,
    }
    if error:
        return found

    # Name the registration. Discovery would describe the enclosing main checkout
    # when .git is missing, and would re-register a tree moved to quarantine.
    def inspect(cwd: Path, *arguments: str) -> str:
        return git(cwd, "--git-dir", str(admin), *arguments, timeout=10)

    status: list[str] | None = None
    warnings = b""
    try:
        uncommitted = any((admin / name).exists() for name in AUTOSTASHES)
        nested = (admin / "modules").is_dir() and any((admin / "modules").iterdir())
        if path.exists():
            tree = ("--work-tree", str(path))
            # Include ignored and populated submodules; index flags may hide changes.
            # A shared ref named HEAD must not look like an incomplete answer.
            answer = run_git(
                path,
                *("--git-dir", str(admin), *tree),
                *("-c", "core.warnAmbiguousRefs=false"),
                "status",
                "--porcelain=v1",
                "-z",
                "--ignored=matching",
                "--untracked-files=normal",
                "--ignore-submodules=none",
                timeout=10,
            )
            warnings = answer.stderr
            status = [
                entry
                for entry in answer.stdout.decode(errors="surrogateescape").split("\0")
                if entry
            ]
            index = [
                entry
                for entry in inspect(path, *tree, "ls-files", "-v", "-s", "-z").split(
                    "\0"
                )
                if entry
            ]
            hidden = any(entry[0].islower() or entry[0] == "S" for entry in index)
            uncommitted |= hidden or any(
                not entry.startswith("!! ") for entry in status
            )
            nested |= any(
                entry[2:].startswith("160000 ")
                and os.path.lexists(path / entry.partition("\t")[2] / ".git")
                for entry in index
            )
            found["discarded_changes"] = bool(status) or hidden
        else:
            found["changes_error"] = "worktree directory missing"
        # A branch, even one without commits yet, outlives its worktree.
        unreachable = not inspect(admin, "branch", "--show-current").strip() and bool(
            inspect(
                admin,
                "rev-list",
                "--max-count=1",
                "HEAD",
                "--not",
                "--branches",
                "--tags",
                "--remotes",
            )
        )
        unsaved = [
            reason
            for reason, present in (
                ("uncommitted", uncommitted),
                ("nested_repository", nested),
                ("unreachable_commits", unreachable),
            )
            if present
        ]
        if status is not None and not unsaved:
            _require_nothing_hidden(path, status, warnings)
        found["unsaved"] = unsaved
    except (CleanupError, OSError) as exc:
        found.update(discarded_changes=None, changes_error=str(exc))
    return found


def require_saved(path: Path, admin: Path) -> None:
    """Refuse removal while work would be lost, or while that cannot be checked."""
    found = changes(path, None, admin)
    if found["unsaved"] is None:
        raise CleanupError(f"cannot verify unsaved work: {found['changes_error']}")
    if found["unsaved"]:
        raise CleanupError(f"unsaved work remains: {', '.join(found['unsaved'])}")


def require_directory(path: Path, expected: dict[str, Any]) -> None:
    if expected.get("birth_time_ns") is None:
        raise CleanupError("worktree directory birth time is unavailable")
    if identity(path) != expected:
        raise CleanupError(f"directory identity changed: {path}")


def remove_tree(path: Path, expected: dict[str, Any]) -> None:
    """Remove contents through the pinned leaf, not a later path-selected root."""
    if expected.get("birth_time_ns") is None:
        raise CleanupError("worktree directory birth time is unavailable")
    parent = open_directory(path.parent)
    try:
        leaf = os.open(
            path.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent
        )
        try:
            if opened_identity(leaf) != expected:
                raise CleanupError("quarantine identity changed before removal")
            st = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
            if not stat.S_ISDIR(st.st_mode) or identity(path) != expected:
                raise CleanupError("quarantine path moved before removal")
            grant_owner_access(leaf)
            clear_directory(leaf)
            if identity(path) != expected:
                raise CleanupError("quarantine generation replaced during removal")
            # rmdir can remove only an empty entry, never a successor's files.
            os.rmdir(path.name, dir_fd=parent)
        finally:
            os.close(leaf)
    finally:
        os.close(parent)


def clear_directory(fd: int, *, administration: bool = False) -> None:
    # Keep the token until Git's backlink has been removed, so a retry can
    # never create a new token for a half-unregistered old generation.
    last = ("gitdir", TOKEN_FILE) if administration else ()
    empty_directory(fd, keep=last)
    for name in last:
        with suppress(FileNotFoundError):
            os.unlink(name, dir_fd=fd)
    os.fsync(fd)
    if os.listdir(fd):
        raise CleanupError("pinned directory is still being written")


def unregister(common: Path, row: dict[str, Any]) -> None:
    """Invalidate only the opened administrative inode, never a path-selected tree.

    Git can prune a missing worktree and reuse its management name during this
    call. Descriptor-relative removal keeps that replacement untouched. Leave
    the empty management directory for Git's ordinary prune/GC: rmdir by name
    would reintroduce the same replacement race.
    """
    if row.get("registration_lost_at"):
        return
    admin = Path(row["admin"])
    if admin.parent != common / "worktrees" or admin.is_symlink():
        raise CleanupError("administrative directory is outside this repository")
    try:
        fd = open_directory(admin)
    except FileNotFoundError:
        return
    try:
        actual = admin_identity(fd)
        if not same_registration(actual, row["admin_identity"]):
            return  # The old registration already disappeared; keep its successor.
        clear_directory(fd, administration=True)
    finally:
        os.close(fd)
