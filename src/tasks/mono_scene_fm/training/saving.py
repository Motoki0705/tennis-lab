"""The files of a run, on the server first and then on Drive.

A run goes on from the files on the server, which are complete before anything is sent.
Drive holds a copy. A checkpoint on the way that cannot be sent is reported and left
behind, because the next one replaces it. The last one has to arrive.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

import torch

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.artifact_store import ArtifactStore, ArtifactStoreError
from src.utils.io import save_json_atomic

from ..features.inputs import Row
from .ending import Progress

LAST = Path("logs/version_0/checkpoints/last.ckpt")
RECOVERY = (LAST.with_name("resume-0.ckpt"), LAST.with_name("resume-1.ckpt"))
MANIFEST = "checkpoint.json"

# Seconds before each further attempt at a file. The supervisor of the job ends it when
# its own record cannot reach Drive for 10 minutes, so that waiting longer is useless.
PAUSES = (15.0, 60.0, 180.0)
# What rclone allows itself for one attempt: the upload, the rename and the clean-up.
ATTEMPT_SECONDS = 3600.0 + 900.0 + 300.0


def save_checkpoint(root: Path, state: Row, every: int, *, last: bool) -> list[Path]:
    """The file and then the manifest that names it, complete before anything is sent.

    Never overwrite the file that the manifest names. Only the final step produces LAST.
    """
    step = state["step"]
    checkpoint = root / (LAST if last else RECOVERY[(step // every) % 2])
    pending = checkpoint.with_suffix(".tmp")
    torch.save(state, pending)
    pending.replace(checkpoint)
    # From here on a restart on the server finds this checkpoint, sent or not.
    manifest = save_json_atomic(
        dict(step=step, file=checkpoint.name, sha256=file_sha256(checkpoint)),
        root / MANIFEST,
    )
    return [checkpoint, manifest]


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
        failure = dict(
            step=step, seconds=time.monotonic() - start, error=str(exc).strip()
        )
        line = "!" * 72
        print(
            f"{line}\nThe checkpoint after update {step} is NOT on Drive. Training goes "
            f"on.\nThe server has it: {store.local_root}\n{failure['error']}\n{line}",
            file=sys.stderr,
            flush=True,
        )
        return failure
    return None
