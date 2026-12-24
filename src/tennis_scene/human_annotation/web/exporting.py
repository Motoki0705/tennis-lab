"""Interruptible export subprocesses with private staging before publication."""

from __future__ import annotations

import multiprocessing
import threading
import time
from collections.abc import Callable
from multiprocessing.connection import Connection
from pathlib import Path
from tempfile import TemporaryDirectory

from src.tennis_scene.human_annotation.export import (
    ClipExportPlan,
    ExportSettings,
    encode_clip,
    publish_export,
)


class ExportCancelled(Exception):
    """The encoding child has stopped and unpublished output has been removed."""


def _encode_worker(
    plan: ClipExportPlan, staging: Path, crf: int, channel: Connection
) -> None:
    """Spawn-safe entrypoint. Only writes inside a private staging directory.

    A server keeps running while its checkout is updated, and this process imports the new
    code. So the parameters stay as they are, and a message of a new kind gets a new name:
    servers skip names that they do not know.
    """
    last_report = 0.0

    def progress(completed: int, total: int) -> None:
        nonlocal last_report
        now = time.monotonic()
        if completed == total or now - last_report >= 0.25:
            channel.send(("frames", completed, total))
            last_report = now

    try:
        encode_clip(
            plan,
            staging,
            crf=crf,
            on_progress=progress,
            on_cpu=lambda reason: channel.send(("cpu", reason)),
        )
        channel.send(("done",))
    except Exception as error:
        channel.send(("error", f"{type(error).__name__}: {error}"))
    finally:
        channel.close()


def export_interruptibly(
    plan: ClipExportPlan,
    settings: ExportSettings,
    cancel: threading.Event,
    on_progress: Callable[[int, int], None],
    on_cpu: Callable[[str], None],
) -> None:
    """Stop even a blocked/native encoder, then delete its private partial files.

    The callbacks are those of :func:`encode_clip`.
    """
    if cancel.is_set():
        raise ExportCancelled()
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=".clip-export-", dir=plan.layout.root
    ) as temp:
        staging = Path(temp) / plan.clip_name
        context = multiprocessing.get_context("spawn")
        receiver, sender = context.Pipe(duplex=False)
        process = context.Process(
            target=_encode_worker,
            args=(plan, staging, settings.crf, sender),
            name=f"export-{plan.clip_name}",
        )
        done = False
        started = False
        try:
            process.start()
            started = True
            sender.close()
            while True:
                if cancel.is_set():
                    raise ExportCancelled()
                if receiver.poll(0.1):
                    try:
                        message = receiver.recv()
                    except EOFError:
                        break
                    if message[0] == "frames":
                        on_progress(message[1], message[2])
                    elif message[0] == "cpu":
                        on_cpu(message[1])
                    elif message[0] == "error":
                        raise RuntimeError(message[1])
                    elif message[0] == "done":
                        done = True
                elif not process.is_alive():
                    # The child can send its final message between poll timing
                    # out and the exit check. Drain that message before exiting.
                    if receiver.poll():
                        continue
                    break
            # A successful encoder can take longer than a fixed grace period to
            # finish native/Python teardown after sending its final message and
            # closing the pipe. Keep waiting for the real exit while preserving
            # cancellation responsiveness.
            while process.exitcode is None:
                if cancel.is_set():
                    raise ExportCancelled()
                process.join(timeout=0.1)
            if not done or process.exitcode != 0:
                raise RuntimeError(
                    f"Export worker exited unexpectedly: {process.exitcode}"
                )
            if cancel.is_set():
                raise ExportCancelled()
            publish_export(staging, plan, overwrite=settings.overwrite)
        finally:
            if started:
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=2)
                if process.is_alive():
                    process.kill()
                    process.join()
                process.close()
            receiver.close()
            sender.close()
