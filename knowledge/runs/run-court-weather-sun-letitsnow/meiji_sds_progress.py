"""Record SDS updates and persist atomic continuation checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import TextIO


def publish_progress(checkpoint: Path, minimum_step: int, end: int, drive: str) -> None:
    import tempfile

    import torch

    # The renderer replaces the trainer checkpoint atomically. A hard link
    # captures the current inode even while the next updates are running.
    with tempfile.TemporaryDirectory(dir=checkpoint.parent) as temporary:
        snapshot = Path(temporary) / checkpoint.name
        os.link(checkpoint, snapshot)
        data = torch.load(snapshot, map_location="cpu", weights_only=True)
        step = data["step"]
        if not minimum_step <= step <= end:
            raise ValueError("Unexpected production checkpoint step")
        output = checkpoint.parent / "progress" / f"{step:04d}"
        if output.exists():
            return
        output.mkdir(parents=True)
        final = output / checkpoint.name
        snapshot.replace(final)
        with (output / "checkpoint.sha256").open("wb") as receipt:
            subprocess.run(
                ["sha256sum", final.name], cwd=output, stdout=receipt, check=True
            )
        subprocess.run(
            [
                "rclone",
                "copy",
                "--checksum",
                "--no-traverse",
                str(output),
                f"{drive}/progress/{step:04d}",
            ],
            timeout=120,
            check=True,
        )


def read_segment(
    stream: TextIO, checkpoint: Path, begin: int, end: int, drive: str
) -> None:
    step = begin
    log_path = checkpoint.with_name("sds-updates.jsonl")
    with log_path.open("x") as log:
        for line in stream:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
            if not line.startswith('{"event": "sds_update"'):
                continue
            event = json.loads(line)
            previous = step
            step = event["step"]
            if (
                type(step) is not int
                or not previous + 1 == step <= end
                or event["optimizer_step"] is not True
                or event["appearance_weights_changed"] is not True
            ):
                raise ValueError("The production SDS optimizer did not advance")
            # The vendor writes the checkpoint after printing its step log.
            # The next step is the first notification that guarantees it exists.
            if previous > begin and previous % 25 == 0:
                publish_progress(checkpoint, previous, end, drive)
    if step != end:
        raise ValueError(f"SDS stopped after {step} updates, expected {end}")
    publish_progress(checkpoint, end, end, drive)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("begin", type=int)
    parser.add_argument("end", type=int)
    parser.add_argument("drive")
    args = parser.parse_args()
    read_segment(sys.stdin, args.checkpoint, args.begin, args.end, args.drive)


if __name__ == "__main__":
    main()
