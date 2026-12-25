"""Encode the clip videos of a match with the encoder that the command names."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from time import sleep
from typing import Protocol

import av

from src.tennis_scene.human_annotation.export import ClipExportPlan, encode_clip
from src.utils.processes import spawn_pool
from src.utils.video.gpu import GpuVideoMemoryTaken, GpuVideoUnavailable

ENCODERS = ("gpu", "cpu")
RETRY_SECONDS = 10.0


class ClipEncoder(Protocol):
    """Write the videos and the manifest of a clip into an empty directory."""

    def __call__(self, plan: ClipExportPlan, directory: Path, *, crf: int) -> None: ...


def _show_devices(cuda_devices: str | None) -> None:
    """Undo for this process what the match build does to its own environment."""
    if cuda_devices is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_devices


def encode_on_gpu(plan: ClipExportPlan, directory: Path, *, crf: int) -> None:
    """Wait while other programs fill the GPU, and try a second time if it fails.

    A program that starts now can take the memory that was free a moment ago.
    """
    waiting = failed = False
    while True:
        try:
            encode_clip(plan, directory, crf=crf, encoder="gpu")
            return
        except GpuVideoMemoryTaken as reason:
            if not waiting:
                print(f"media/{plan.clip_name}: waiting. {reason}", flush=True)
            waiting = True
        except GpuVideoUnavailable as reason:
            raise GpuVideoUnavailable(
                f"{reason}. Choose --export-encoder cpu to encode on the CPU"
            ) from reason
        except av.FFmpegError as error:
            if failed:
                raise RuntimeError(f"Encoding on the GPU failed twice: {error}") from error
            print(f"media/{plan.clip_name}: encoding once more after: {error}", flush=True)
            failed = True
        sleep(RETRY_SECONDS)


@contextmanager
def clip_encoder(name: str, cuda_devices: str | None) -> Iterator[ClipEncoder]:
    """Yield the chosen encoder. The GPU is used by a process of its own.

    Args:
        cuda_devices: ``CUDA_VISIBLE_DEVICES`` as the caller of the match build set it.
    """
    if name == "cpu":
        yield partial(encode_clip, encoder="cpu")
        return
    with spawn_pool(1, initializer=_show_devices, initargs=(cuda_devices,)) as pool:

        def encode(plan: ClipExportPlan, directory: Path, *, crf: int) -> None:
            pool.submit(encode_on_gpu, plan, directory, crf=crf).result()

        yield encode
