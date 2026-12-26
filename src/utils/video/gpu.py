"""Leave to use the video circuits of the GPU next to whatever else runs on it.

Decoding and encoding video (NVDEC, NVENC) hardly slows a training down, but it needs
some of the memory the training may want to have as well. So it is only used while
enough memory stays free, and by one process at a time: two processes that look at the
same free memory would both take it.
"""

from __future__ import annotations

import fcntl
import os
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import av

# Measured on an RTX 5060 Ti for H.264 of 1920x1080, decoded and encoded without B-frames:
# 0.39 GiB for three videos at once, 0.45 GiB for four. Larger pictures need more, and so
# do those that src.utils.video.resample draws anew: 0.55 GiB for three, 0.68 GiB for four.
CONTEXT_MIB = 200
VIDEO_MIB = 70
REDRAWN_VIDEO_MIB = 130
MEASURED_PIXELS = 1920 * 1080
# Left to the programs that are on the GPU already.
SPARE_MIB = 300


class GpuVideoUnavailable(RuntimeError):
    """The message tells the person who is waiting why the GPU is not used."""


class GpuVideoMemoryTaken(GpuVideoUnavailable):
    """Other programs fill the GPU for now. A later attempt can find room."""


def _free_memory_mib() -> int:
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    command = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    try:
        answer = subprocess.run(
            [*command, f"--id={device}"],
            capture_output=True,
            check=True,
            text=True,
            timeout=30,
        )
        return int(answer.stdout.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as error:
        raise GpuVideoUnavailable("NVIDIA の GPU が見つかりません") from error


@contextmanager
def reserve_gpu_video(videos: int, *, pixels: int, redrawn: bool = False) -> Iterator[int]:
    """Wait for other users of the video circuits, then yield how many videos may run at once.

    The number is between 1 and ``videos`` and holds until the context is left. Every
    decoder and encoder has to be closed by then.

    Args:
        pixels: Width times height of the largest pictures.
        redrawn: The GPU also draws the pictures of a video anew.

    Raises:
        GpuVideoMemoryTaken: Not even memory for one video.
        GpuVideoUnavailable: No usable GPU.
    """
    if os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
        raise GpuVideoUnavailable("GPU を使わない設定で動いています")
    if "h264_nvenc" not in av.codecs_available:
        raise GpuVideoUnavailable("PyAV が GPU での圧縮に対応していません")
    video = REDRAWN_VIDEO_MIB if redrawn else VIDEO_MIB
    each = video * max(1.0, pixels / MEASURED_PIXELS)
    # In the directory all programs of this machine share, whichever checkout they run from.
    name = f"tennis-lab-gpu-video-{os.getuid()}.lock"
    with (Path(tempfile.gettempdir()) / name).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        free = _free_memory_mib()
        possible = int((free - SPARE_MIB - CONTEXT_MIB) / each)
        if possible < 1:
            needed = round(SPARE_MIB + CONTEXT_MIB + each)
            raise GpuVideoMemoryTaken(
                f"GPU の空きメモリが {free} MiB しかありません。{needed} MiB 必要です"
            )
        yield min(videos, possible)


__all__ = ["GpuVideoMemoryTaken", "GpuVideoUnavailable", "reserve_gpu_video"]
