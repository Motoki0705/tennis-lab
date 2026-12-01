"""Transport for a registry reader/saver pinned to the invoking code."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

from lib.state_files import StateFileError
from runtime.context import native_binary

from . import metrics


class RegistryConflict(ValueError):
    """An observation no longer authorizes writes in this transaction."""


class RegistryStateError(ValueError):
    """Persisted registry data failed to load or validate."""

    def __init__(self, reason: str, path: Path, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason
        self.path = path


class NativeRegistry:
    def __init__(self, path: Path, process: subprocess.Popen[bytes]) -> None:
        self.path = path
        self.process = process

    @classmethod
    @contextmanager
    def open(
        cls, path: Path, root_fd: int | None, lock_fd: int | None
    ) -> Iterator[NativeRegistry]:
        argv = [str(native_binary("tl-registry"))]
        inherited = []
        for option, fd in (("--root-fd", root_fd), ("--lock-fd", lock_fd)):
            if fd is not None:
                argv.extend((option, str(fd)))
                inherited.append(fd)
        observe = metrics.observing()
        if observe:
            argv.append("--metrics")
        try:
            with metrics.timed("registry.start"):
                child = subprocess.Popen(
                    argv,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    pass_fds=tuple(inherited),
                    start_new_session=True,
                )
        except OSError as exc:
            raise RegistryStateError("registry_native_failed", path, str(exc)) from exc
        assert child.stdin is not None and child.stdout is not None
        try:
            yield cls(path, child)
        finally:
            with suppress(BrokenPipeError):
                child.stdin.close()
            child.stdout.close()
            child.wait()

    def request(self, op: str, **fields: Any) -> Any:
        stdin, stdout = self.process.stdin, self.process.stdout
        assert stdin is not None and stdout is not None
        with metrics.timed("registry.ipc"):
            try:
                payload = json.dumps(
                    {"op": op, **fields}, ensure_ascii=False, separators=(",", ":")
                ).encode()
                stdin.write(payload + b"\n")
                stdin.flush()
                line = stdout.readline()
            except OSError as exc:
                raise RegistryStateError(
                    "registry_native_failed", self.path, f"tl-registry {op}: {exc}"
                ) from exc
            if not line:
                raise RegistryStateError(
                    "registry_native_failed",
                    self.path,
                    f"tl-registry exited during {op}",
                )
            try:
                response = json.loads(line)
                for name, size, seconds in response.get("reads", ()):
                    metrics.registry_file_read(self.path.parent / name, size, seconds)
                error = response.get("error")
                if error is None:
                    return response["result"]
                reason, detail = error["reason"], error["detail"]
                path = self.path.parent / error["path"]
                if "entry" in error:
                    failure: Exception = StateFileError(
                        path,
                        reason,
                        entry=error["entry"],
                        location=self.path.parent / error["location"],
                        error_number=error.get("errno"),
                    )
                elif reason == "registry_conflict":
                    failure = RegistryConflict(detail)
                else:
                    failure = RegistryStateError(reason, path, detail)
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                raise RegistryStateError(
                    "registry_native_protocol",
                    self.path,
                    "invalid tl-registry response",
                ) from exc
            raise failure
