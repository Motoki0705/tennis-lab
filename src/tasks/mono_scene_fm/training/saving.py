"""The files of a run, on the server first and then on Drive.

A run goes on from the files on the server, which are complete before anything is sent.
Drive holds a copy. A checkpoint on the way that cannot be sent is reported and left
behind, because the next one replaces it. The last one has to arrive.

With ``Saver`` the updates go on meanwhile.
"""

from __future__ import annotations

import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Self

import torch

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.artifact_store import ArtifactStore, ArtifactStoreError
from src.utils.io import save_json_atomic

from ..features.inputs import Row
from .disk import SharedDisk, digest
from .ending import RECORD_SECONDS, Progress

LOG = Path("logs/version_0/metrics.jsonl")
LAST = Path("logs/version_0/checkpoints/last.ckpt")
RECOVERY = (LAST.with_name("resume-0.ckpt"), LAST.with_name("resume-1.ckpt"))
MANIFEST = "checkpoint.json"

# Seconds before each further attempt at a file. The supervisor of the job ends it when
# its own record cannot reach Drive for 10 minutes, so that waiting longer is useless.
PAUSES = (15.0, 60.0, 180.0)
# What rclone allows itself for one attempt: the upload, the rename and the clean-up.
ATTEMPT_SECONDS = 3600.0 + 900.0 + 300.0


def save_checkpoint(
    states: Mapping[Path, Row],
    every: int,
    *,
    last: bool,
    sha256: Callable[[Path], str] = file_sha256,
) -> list[Path]:
    """The files and then the manifests that name them, complete before anything is sent.

    ``states`` has the directory of every run that trains in this process, mostly of one.
    Several go on together or not at all: until the files of all are there, no manifest
    names a new one. Never overwrite the file that a manifest names. Only the final step
    produces LAST.
    """
    files, manifests = [], []
    for root, state in states.items():
        step = state["step"]
        checkpoint = root / (LAST if last else RECOVERY[(step // every) % 2])
        pending = checkpoint.with_suffix(".tmp")
        torch.save(state, pending)
        pending.replace(checkpoint)
        files.append(checkpoint)
        manifests.append(
            dict(step=step, file=checkpoint.name, sha256=sha256(checkpoint))
        )
    # From here on a restart on the server finds these checkpoints, sent or not.
    return files + [
        save_json_atomic(manifest, root / MANIFEST)
        for root, manifest in zip(states, manifests, strict=True)
    ]


def send(
    store: ArtifactStore, paths: Sequence[Path], progress: Progress | None = None
) -> None:
    """In this order: a manifest comes after the file that it names.

    A slow Drive is no stuck disk: ``progress`` expects no reads during an attempt.
    """
    for path in paths:
        for pause in (*PAUSES, None):
            sending = progress.without_reads(ATTEMPT_SECONDS) if progress else None
            try:
                with sending or nullcontext():
                    store.publish_file(path)
                break
            except ArtifactStoreError as exc:
                if pause is None:
                    exc.add_note(f"{path.name}: {len(PAUSES) + 1} attempts. {path}")
                    raise
                print(
                    f"{path.name} was not sent, next attempt in {pause:g} s: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(pause)


def send_or_warn(
    store: ArtifactStore,
    paths: Sequence[Path],
    step: int,
    progress: Progress | None = None,
) -> Row | None:
    """What was not sent after update ``step``, if anything. The run goes on.

    After a failure, the next checkpoint may replace the file that the manifest on Drive
    still names. Until that manifest follows, its SHA-256 refuses the pair on Drive.
    """
    start = time.monotonic()
    try:
        send(store, paths, progress)
    except ArtifactStoreError as exc:
        return _not_sent(store.local_root, step, start, exc)
    return None


def _not_sent(root: Path, step: int, start: float, exc: ArtifactStoreError) -> Row:
    failure = dict(step=step, seconds=time.monotonic() - start, error=str(exc).strip())
    line = "!" * 72
    print(
        f"{line}\nThe checkpoint after update {step} is NOT on Drive. Training goes "
        f"on.\nThe server has it: {root}\n{failure['error']}\n{line}",
        file=sys.stderr,
        flush=True,
    )
    return failure


def copied(value: Any) -> Any:
    """The state as it is now, in RAM: what follows changes the tensors in place."""
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {key: copied(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        items = [copied(item) for item in value]
        return items if isinstance(value, list) else tuple(items)
    return value


class Saver:
    """Writes and sends the checkpoints of a run while its updates go on, or those of all
    the runs that train in this process. ``roots`` are their directories in the store.

    One at a time: the next one waits until this one is on Drive or given up, and the
    last one is written and sent before ``save`` returns. The files and their order are
    those of ``save_checkpoint`` and ``send``, so that a restart finds either the new
    checkpoint or the one before it. An error on the server ends the run at the next
    ``news``. What Drive does not take is told there, and kept in ``unsent``.
    """

    def __init__(
        self,
        store: ArtifactStore,
        roots: Sequence[Path],
        every: int,
        disk: SharedDisk | None,
    ) -> None:
        self.store, self.roots, self.every, self.disk = store, roots, every, disk
        self.logs = [root / LOG for root in roots]
        self.unsent: list[Row] = []
        self.stopped_seconds = 0.0  # the updates, for all checkpoints but the last
        self._work: tuple[threading.Thread, Future[Row]] | None = None
        self._news: deque[Row] = deque()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        """After an error of the run, a checkpoint may still be on its way."""
        if self._work is None:
            return
        thread, found = self._work
        thread.join(RECORD_SECONDS)
        left = "is not finished" if thread.is_alive() else found.exception()
        if left is not None:
            print(f"The latest checkpoint: {left}", file=sys.stderr, flush=True)

    def news(self) -> Row:
        """For the log of an update: a checkpoint that has come to its end before it."""
        if self._work is not None and not self._work[0].is_alive():
            self._collect(*self._work)
        return self._news.popleft() if self._news else {}

    def _collect(self, thread: threading.Thread, work: Future[Row]) -> None:
        """Python must not end while the thread gives back the memory of the copy."""
        thread.join()
        self._work = None
        found = work.result()
        if "checkpoint_not_sent" in found:
            self.unsent.append(found["checkpoint_not_sent"])
        self._news.append(found)

    def save(self, states: Sequence[Row], *, last: bool) -> None:
        """In the order of ``roots``, all after the same update."""
        start = time.monotonic()
        if self._work is not None:
            self._collect(*self._work)
        if last:
            files = self._write(states, last=True)
            progress = None if self.disk is None else self.disk.progress
            send(self.store, (*self.logs, *files), progress)
            return
        states, sizes = copied(states), [log.stat().st_size for log in self.logs]
        stopped = time.monotonic() - start
        self.stopped_seconds += stopped
        work: Future[Row] = Future()

        def beside() -> None:
            try:
                work.set_result(self._save(states, sizes, stopped))
            except BaseException as exc:
                work.set_exception(exc)

        # Python waits for other threads than daemons before it ends, see ``ending``.
        thread = threading.Thread(target=beside, daemon=True, name="fm-checkpoint")
        thread.start()
        self._work = thread, work

    def _write(self, states: Sequence[Row], *, last: bool) -> list[Path]:
        def paced(path: Path) -> str:
            """The grids are read at the same time, and all reads share one limit."""
            disk = self.disk
            found: str = file_sha256(path) if disk is None else digest(path, disk)
            return found

        of_runs = dict(zip(self.roots, states, strict=True))
        return save_checkpoint(of_runs, self.every, last=last, sha256=paced)

    def _save(self, states: Sequence[Row], sizes: Sequence[int], stopped: float) -> Row:
        start, root = time.monotonic(), self.store.local_root
        step = states[0]["step"]
        files = self._write(states, last=False)
        failure = None
        # Reads go on, but the watch over them is as patient as with nothing beside it.
        progress = None if self.disk is None else self.disk.progress
        sending = time.monotonic()
        try:
            with TemporaryDirectory(dir=root, prefix="sending-") as temp:
                # A log grows, and rclone refuses a file that changes under its reads.
                parts = []
                for log, size in zip(self.logs, sizes, strict=True):
                    part = Path(temp) / self.store.relative_path(log)
                    part.parent.mkdir(parents=True)
                    with log.open("rb") as whole:
                        part.write_bytes(whole.read(size))
                    parts.append(part)
                send(self.store.at(Path(temp)), parts, progress)
            send(self.store, files, progress)
        except ArtifactStoreError as exc:
            failure = _not_sent(root, step, sending, exc)
        seconds = time.monotonic() - start
        found = dict(step=step, stopped_seconds=stopped, seconds=seconds)
        return dict(checkpoint=found) | (
            dict(checkpoint_not_sent=failure) if failure is not None else {}
        )
