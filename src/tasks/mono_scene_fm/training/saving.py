"""The files of a run, on the server first and then on Drive.

A run goes on from the files on the server, which are complete before anything is sent.
Drive holds a copy. A checkpoint on the way that cannot be sent is reported and left
behind, because the next one replaces it. The last one has to arrive.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Sequence
from pathlib import Path

from src.utils.artifact_store import ArtifactStore, ArtifactStoreError

from ..features.inputs import Row

# Seconds before each further attempt at a file. The supervisor of the job ends it when
# its own record cannot reach Drive for 10 minutes, so that waiting longer is useless.
PAUSES = (15.0, 60.0, 180.0)


def send(store: ArtifactStore, paths: Sequence[Path]) -> None:
    """In this order: a manifest comes after the file that it names."""
    for path in paths:
        for pause in (*PAUSES, None):
            try:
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


def send_or_warn(store: ArtifactStore, paths: Sequence[Path], step: int) -> Row | None:
    """What was not sent after update ``step``, if anything. The run goes on.

    After a failure, the next checkpoint may replace the file that the manifest on Drive
    still names. Until that manifest follows, its SHA-256 refuses the pair on Drive.
    """
    start = time.monotonic()
    try:
        send(store, paths)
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
