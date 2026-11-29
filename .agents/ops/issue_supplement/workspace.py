"""Disposable model checkouts and integrity checks for the trusted controller."""

from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

from lib.git_environment import git_environment
from runtime.context import current


class WorkspaceError(RuntimeError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class TrustedCheckout:
    def __init__(self, package: Path, run_dir: Path) -> None:
        context = current()
        self.root = context.repo_root
        self.source = context.code_root
        self.package = package.relative_to(self.source)
        self.run_dir = run_dir.resolve()
        if any(self.run_dir.is_relative_to(root) for root in (self.root, self.source)):
            raise WorkspaceError("private_directory_inside_checkout")
        self.assets: dict[Path, bytes] = {}
        if context.mode == "generation":
            assert context.source_sha is not None
            self.head = context.source_sha
            self.baseline = None
            return
        try:
            toplevel = Path(
                os.fsdecode(self.git("rev-parse", "--show-toplevel", cwd=self.source)).strip()
            )
            if toplevel != self.source:
                raise WorkspaceError("invalid_controller_checkout")
            self.head = self.git("rev-parse", "HEAD", cwd=self.source).decode().strip()
        except (OSError, subprocess.SubprocessError) as exc:
            raise WorkspaceError("invalid_controller_checkout") from exc
        # A model must start from the same committed code that performs checks.
        # Verify the index matches HEAD completely (including gitlinks), while
        # ignoring submodule working trees that a self-hosted runner may retain
        # at an older commit when actions/checkout runs with submodules: false.
        try:
            self.git(
                "diff",
                "--cached",
                "--quiet",
                "--no-ext-diff",
                "--no-textconv",
                "HEAD",
                "--",
                cwd=self.source,
            )
            self.git(
                "diff",
                "--quiet",
                "--no-ext-diff",
                "--no-textconv",
                "--ignore-submodules=all",
                "--",
                cwd=self.source,
            )
        except subprocess.CalledProcessError as exc:
            if exc.returncode == 1:
                raise WorkspaceError("dirty_controller_checkout") from exc
            raise WorkspaceError("invalid_controller_checkout") from exc
        except (OSError, subprocess.SubprocessError) as exc:
            raise WorkspaceError("invalid_controller_checkout") from exc
        try:
            self.baseline = self.snapshot()
        except (OSError, subprocess.SubprocessError) as exc:
            raise WorkspaceError("invalid_controller_checkout") from exc

    def git(self, *args: str, cwd: Path | None = None) -> bytes:
        return subprocess.run(
            [
                "git",
                "--no-optional-locks",
                "-c",
                "core.hooksPath=/dev/null",
                "-C",
                str(self.root if cwd is None else cwd),
                *args,
            ],
            env=git_environment(),
            check=True,
            capture_output=True,
            timeout=30,
        ).stdout

    def snapshot(self) -> tuple[bytes, bytes, list[tuple[bytes, int, bytes]], bytes]:
        index = self.git("ls-files", "--stage", "-z", cwd=self.source)
        files = []
        for entry in index.split(b"\0"):
            if not entry:
                continue
            metadata, name = entry.split(b"\t", 1)
            if metadata.startswith(b"160000 "):
                continue  # Submodules are not controller files (submodules: false).
            path = self.source / os.fsdecode(name)
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                digest = hashlib.sha256(os.fsencode(os.readlink(path))).digest()
            elif stat.S_ISREG(mode):
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").digest()
            else:
                raise WorkspaceError("controller_checkout_changed")
            files.append((name, mode, digest))
        # Include ignored additions too; the initial files are a baseline, not
        # a blanket exemption for ignored paths. Do not rely on git stat caches.
        return (
            self.git("rev-parse", "HEAD", cwd=self.source),
            index,
            files,
            self.git("ls-files", "--others", "-z", cwd=self.source),
        )

    def committed(self, relative: str) -> bytes:
        path = self.package / relative
        payload = self.git("show", f"{self.head}:{path.as_posix()}")
        asset = self.source / path
        if asset.read_bytes() != payload:
            raise WorkspaceError("controller_asset_not_committed")
        self.assets[asset] = payload
        return payload

    def verify(self, expected: Mapping[Path, bytes]) -> None:
        try:
            if self.baseline is not None and self.snapshot() != self.baseline:
                raise WorkspaceError("controller_checkout_changed")
            if any(path.read_bytes() != payload for path, payload in self.assets.items()):
                raise WorkspaceError("controller_checkout_changed")
            if any(path.read_bytes() != payload for path, payload in expected.items()):
                raise WorkspaceError("model_input_changed")
        except (OSError, subprocess.SubprocessError) as exc:
            raise WorkspaceError("controller_integrity_check_failed") from exc

    @contextmanager
    def disposable(self) -> Iterator[Path]:
        # Each turn starts clean: a writer cannot plant context for a verifier
        # or a repair. History/remote are shared, working files are independent.
        with tempfile.TemporaryDirectory(
            prefix="issue-supplement-", dir=self.run_dir.parent
        ) as temporary:
            checkout = Path(temporary) / "checkout"
            created = False
            try:
                try:
                    self.git("worktree", "add", "--detach", str(checkout), self.head)
                except (OSError, subprocess.SubprocessError) as exc:
                    raise WorkspaceError("model_workspace_setup_failed") from exc
                created = True
                yield checkout
            finally:
                # --force removes model edits and untracked files on every
                # exit, including schema errors and integrity check failures.
                # Remove only this registration; never prune other worktrees.
                if created or checkout.exists():
                    try:
                        self.git("worktree", "remove", "--force", str(checkout))
                    except (OSError, subprocess.SubprocessError) as exc:
                        if created:
                            raise WorkspaceError(
                                "model_workspace_cleanup_failed"
                            ) from exc
