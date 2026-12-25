"""Encode the clip videos of a match with the encoder that the command names."""

from __future__ import annotations

import logging
import os
from functools import partial
from pathlib import Path
from time import sleep
from typing import Protocol

import av

from src.tennis_scene.human_annotation.export import ClipExportPlan, encode_clip
from src.utils.processes import call_in_processes
from src.utils.video.gpu import GpuVideoMemoryTaken, GpuVideoUnavailable

from .deadline import announce_stage

ENCODERS = ("gpu", "cpu")
RETRY_SECONDS = 10.0
_ADVICE = (
    "Run the same command again once the GPU works, "
    "or choose --export-encoder cpu and a new output"
)


class ClipEncoder(Protocol):
    """Write the videos and the manifest of a clip into an empty directory."""

    def __call__(self, plan: ClipExportPlan, directory: Path, *, crf: int) -> None: ...


def _encode(
    plan: ClipExportPlan, directory: Path, crf: int, cuda_devices: str | None
) -> None:
    """Undo for this process what the match build does to its own environment."""
    if cuda_devices is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_devices
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    encode_clip(plan, directory, crf=crf, encoder="gpu")


def encode_on_gpu(
    plan: ClipExportPlan, directory: Path, *, crf: int, cuda_devices: str | None
) -> None:
    """Wait while other programs fill the GPU, and try a second time if it fails.

    A program that starts now can take the memory that was free a moment ago. Every
    attempt has a process of its own, so a failed one leaves nothing on the GPU.
    """
    stage = f"media/{plan.clip_name}"
    waiting = failed = False
    while True:
        try:
            call_in_processes(_encode, [(plan, directory, crf, cuda_devices)])
            return
        except GpuVideoMemoryTaken as reason:
            if not waiting:
                print(f"{stage}: waiting. {reason}", flush=True)
            waiting = True
        except GpuVideoUnavailable as reason:
            raise GpuVideoUnavailable(f"{reason}. {_ADVICE}") from reason
        except av.FFmpegError as error:
            if failed:
                raise RuntimeError(
                    f"Encoding on the GPU failed twice: {error}. {_ADVICE}"
                ) from error
            print(f"{stage}: encoding once more after: {error}", flush=True)
            failed = True
        # The time that others need does not count, as in the queue of the GPU stages.
        announce_stage(stage, timeout_factor=None)
        sleep(RETRY_SECONDS)
        announce_stage(stage)


def clip_encoder(name: str, cuda_devices: str | None) -> ClipEncoder:
    """Return the chosen encoder.

    Args:
        cuda_devices: ``CUDA_VISIBLE_DEVICES`` as the caller of the match build set it.
    """
    if name == "cpu":
        return partial(encode_clip, encoder="cpu")
    return partial(encode_on_gpu, cuda_devices=cuda_devices)
