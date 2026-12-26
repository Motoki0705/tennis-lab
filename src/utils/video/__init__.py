"""Shared video streaming utilities.

What works on tensors is imported on its first use. Programs that only read, cut or show
videos start without the seconds that loading torch takes.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from src.utils.video.audio import audio_envelope, read_audio_mono
from src.utils.video.encoding import encode_jpeg, iter_selected_video_jpegs
from src.utils.video.prefetch import PrefetchIterator
from src.utils.video.reader import (
    OpenCVVideoFrameReader,
    RandomAccessVideoReader,
    VideoReadError,
    probe_video_info,
    read_video_frame,
    read_video_rgb,
)
from src.utils.video.sampling import (
    parse_time_seconds,
    sample_frame_indices_by_time_ranges,
    sample_step_seconds,
    sample_uniform_frame_indices,
)
from src.utils.video.types import FramePacket, TemporalBatch, TemporalWindow, VideoInfo
from src.utils.video.windows import (
    build_window_starts,
    chunked,
    iter_temporal_windows,
)
from src.utils.video.writer import VideoWriter, save_video_rgb
from src.utils.video.youtube import (
    download_youtube_video,
    find_downloaded_video,
    h264_encoder_args,
    transcode_h264_video,
)

if TYPE_CHECKING:
    from src.utils.video.batching import iter_temporal_batches
    from src.utils.video.transforms import (
        BgrToRgbUint8Transform,
        BgrToTensorTransform,
    )

_ON_TENSORS = {
    "BgrToRgbUint8Transform": "transforms",
    "BgrToTensorTransform": "transforms",
    "iter_temporal_batches": "batching",
}

__all__ = [
    "audio_envelope",
    "build_window_starts",
    "chunked",
    "BgrToTensorTransform",
    "BgrToRgbUint8Transform",
    "encode_jpeg",
    "FramePacket",
    "OpenCVVideoFrameReader",
    "RandomAccessVideoReader",
    "PrefetchIterator",
    "TemporalBatch",
    "TemporalWindow",
    "VideoInfo",
    "VideoReadError",
    "VideoWriter",
    "iter_temporal_batches",
    "iter_temporal_windows",
    "iter_selected_video_jpegs",
    "download_youtube_video",
    "find_downloaded_video",
    "h264_encoder_args",
    "parse_time_seconds",
    "probe_video_info",
    "read_audio_mono",
    "read_video_frame",
    "read_video_rgb",
    "sample_frame_indices_by_time_ranges",
    "save_video_rgb",
    "sample_step_seconds",
    "sample_uniform_frame_indices",
    "transcode_h264_video",
]


def __getattr__(name: str) -> Any:
    if name not in _ON_TENSORS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{_ON_TENSORS[name]}"), name)
    globals()[name] = value
    return value
