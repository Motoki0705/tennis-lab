"""Record SDS updates and persist atomic continuation checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import TextIO

AMP_DRIVE_INTERVAL = 5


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
    stream: TextIO,
    checkpoint: Path,
    begin: int,
    end: int,
    drive: str,
    *,
    amp_backoff: bool = False,
) -> None:
    step = begin
    first_attempt = None
    last_scale = None
    skipped = []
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
            if type(step) is not int or not previous + 1 == step <= end:
                raise ValueError("The production SDS optimizer did not advance")
            if amp_backoff:
                before, after = event["scaler_before"], event["scaler_after"]
                advanced = event["optimizer_step"]
                rgb_finite = event["rgb_gradient_finite"]
                if (
                    type(advanced) is not bool
                    or type(rgb_finite) is not bool
                    or type(event["appearance_weights_changed"]) is not bool
                    or not 0 < before < float("inf")
                    or not 0 < after < float("inf")
                    or (last_scale is not None and before != last_scale)
                    or (advanced and after not in (before, 2 * before))
                    or (
                        not advanced
                        and (after != before / 2 or event["appearance_weights_changed"])
                    )
                ):
                    raise ValueError("Invalid dynamic GradScaler transition")
                if first_attempt is None:
                    first_attempt = event
                    if begin == 2 and (event["view"], event["clip_start"], before) != (
                        "frame_000161",
                        125,
                        128.0,
                    ):
                        raise ValueError(
                            "Rain step 3 differs from the pinned diagnosis"
                        )
                last_scale = after
                if not advanced:
                    skipped.append(
                        {
                            "step": step,
                            "scale_before": before,
                            "scale_after": after,
                            "rgb_gradient_finite": rgb_finite,
                        }
                    )
                # The AMP fork saves atomically before it logs each attempt.
                if step < end and (not advanced or step % AMP_DRIVE_INTERVAL == 0):
                    publish_progress(checkpoint, step, end, drive)
                continue
            if (
                event["optimizer_step"] is not True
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
    if amp_backoff:
        report = {
            "schema": "court_weather_sun_w2_rain_amp_segment_v1",
            "checkpoint_step": begin,
            "last_attempt": end,
            "optimizer_steps": end - begin - len(skipped),
            "n_skipped": len(skipped),
            "skipped": skipped,
            "first_attempt": first_attempt,
            "final_scale": last_scale,
        }
        checkpoint.with_name("sds-amp.json").write_text(
            json.dumps(report, allow_nan=False) + "\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("begin", type=int)
    parser.add_argument("end", type=int)
    parser.add_argument("drive")
    parser.add_argument("--amp-backoff", action="store_true")
    args = parser.parse_args()
    read_segment(
        sys.stdin,
        args.checkpoint,
        args.begin,
        args.end,
        args.drive,
        amp_backoff=args.amp_backoff,
    )


if __name__ == "__main__":
    main()
