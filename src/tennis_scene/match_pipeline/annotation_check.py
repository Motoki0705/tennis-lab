"""Run the same validation from ./check without exposing the checkout."""

from __future__ import annotations

import json
import os
import re
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread

_MAX_CANDIDATE_BYTES = 64 << 20
_REQUEST_NAME = re.compile(r"([a-f0-9]{32})\.request")

CHECK = f"""#!/usr/bin/env python
import json
import os
import sys
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

try:
    candidate = Path("annotation.json")
    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError("annotation.json must be a regular file")
    with candidate.open("rb") as stream:
        raw = stream.read({_MAX_CANDIDATE_BYTES + 1})
    if len(raw) > {_MAX_CANDIDATE_BYTES}:
        raise ValueError("annotation.json exceeds the checker request limit")
    exchange = Path(os.environ["TENNIS_MATCH_CHECK_DIR"])
    key = uuid4().hex
    pending = exchange / (key + ".pending")
    pending.write_bytes(raw)
    pending.replace(exchange / (key + ".request"))
    response = exchange / (key + ".response")
    deadline = monotonic() + 10
    while not response.exists():
        if monotonic() >= deadline:
            raise TimeoutError("annotation checker did not respond")
        sleep(0.05)
    error = json.loads(response.read_bytes())
    response.unlink()
    if error is not None:
        raise ValueError(error)
except (OSError, KeyError, ValueError) as error:
    print(error, file=sys.stderr)
    raise SystemExit(1)
print("annotation.json is valid")
""".encode()


def _validate_request(
    directory: int, name: str, validate: Callable[[bytes], object]
) -> str | None:
    try:
        descriptor = os.open(
            name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
        )
        with os.fdopen(descriptor, "rb") as stream:
            status = os.fstat(stream.fileno())
            if not stat.S_ISREG(status.st_mode) or status.st_nlink != 1:
                raise ValueError("annotation checker requires a regular request file")
            raw = stream.read(_MAX_CANDIDATE_BYTES + 1)
        if len(raw) > _MAX_CANDIDATE_BYTES:
            raise ValueError("annotation.json exceeds the checker request limit")
        validate(raw)
    except (OSError, ValueError) as error:
        return str(error)
    return None


@contextmanager
def annotation_check(work: Path, validate: Callable[[bytes], object]) -> Iterator[Path]:
    """Exchange candidate bytes and validation diagnostics through the workspace."""
    with TemporaryDirectory(prefix=".check-", dir=work) as temporary:
        path = Path(temporary)
        # Keep the directory pinned even if the worker renames its path.
        directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        stopped = Event()

        def serve() -> None:
            while not stopped.wait(0.05):
                for name in os.listdir(directory):
                    if stopped.is_set():
                        return
                    request = _REQUEST_NAME.fullmatch(name)
                    if request is None:
                        continue
                    result = _validate_request(directory, name, validate)
                    key = request[1]
                    try:
                        os.unlink(name, dir_fd=directory)
                        pending = key + ".reply"
                        descriptor = os.open(
                            pending,
                            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                            0o600,
                            dir_fd=directory,
                        )
                        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                            json.dump(result, stream)
                        os.replace(
                            pending,
                            key + ".response",
                            src_dir_fd=directory,
                            dst_dir_fd=directory,
                        )
                    except OSError:
                        # The worker may remove or change its own request files.
                        continue

        worker = Thread(target=serve)
        try:
            worker.start()
            try:
                yield path
            finally:
                stopped.set()
                worker.join()
        finally:
            os.close(directory)
