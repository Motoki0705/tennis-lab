"""FFmpeg on the GPU in the process of the tests, where torch may have been there first."""

import ctypes

_SCHED_BLOCKING_SYNC = 4


def let_ffmpeg_use_the_gpu() -> None:
    """Set the way of waiting that FFmpeg asks for. It refuses a GPU that torch set up."""
    cuda = ctypes.CDLL("libcuda.so.1")
    assert cuda.cuInit(0) == 0
    assert cuda.cuDevicePrimaryCtxSetFlags_v2(0, _SCHED_BLOCKING_SYNC) == 0
