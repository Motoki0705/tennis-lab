"""Copy chosen frames of a video into a new H.264 file.

The pictures go from the decoder to the encoder as the camera wrote them (YUV, with its
range and colour tags), or are drawn anew from there. A detour over RGB would cost time
and a little colour. With :class:`Nvenc` they do not even leave the GPU.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import av
from av.codec.hwaccel import HWAccel
from av.container import InputContainer, OutputContainer
from av.video.frame import PictureType, VideoFrame
from av.video.stream import VideoStream

from src.utils.video.gpu import GpuVideoUnavailable
from src.utils.video.reader import VideoReadError
from src.utils.video.resample import CpuResampler, GpuResampler, Resampling

COLOR_TAGS = ("colorspace", "color_range", "color_primaries", "color_trc")
# 8 bits per sample and one colour sample for four pixels. The second one uses the full
# range of values, the third one is how the GPU stores both.
PLAIN_FORMATS = ("yuv420p", "yuvj420p", "nv12")
# H.264 and HEVC let this many pictures be shown before a key frame that is stored earlier.
MAX_REORDERED = 16


@dataclass(frozen=True)
class X264:
    """Encode on the CPU.

    ``crf`` 17 is visually lossless, and 6 more halve the size. ``threads`` holds for
    the decoder and for the encoder; 0 means as many as the computer has.
    """

    crf: int
    preset: str = "veryfast"
    threads: int = 0


@dataclass(frozen=True)
class Nvenc:
    """Decode and encode on the GPU, inside :func:`src.utils.video.gpu.reserve_gpu_video`.

    ``cq`` is not on the scale of x264. The file has no B-frames, which saves memory.
    """

    cq: int
    preset: str = "p2"


class PictureNotPlain(ValueError):
    """The pictures have to be changed for the new file, so they cannot just be copied."""


def _open_source(source: Path, encoder: X264 | Nvenc) -> InputContainer:
    reader: InputContainer
    if isinstance(encoder, X264):
        reader = av.open(str(source))
        context = reader.streams.video[0].codec_context
        context.thread_type, context.thread_count = "AUTO", encoder.threads
        return reader
    on_gpu = HWAccel("cuda", allow_software_fallback=False, is_hw_owned=True)
    try:
        reader = av.open(str(source), hwaccel=on_gpu)
    except RuntimeError as error:  # a codec that the GPU does not know
        raise GpuVideoUnavailable(f"GPU で復号できない動画です（{error}）") from error
    return reader


def _require_plain(frame: VideoFrame) -> None:
    pixels = (frame.sw_format or frame.format).name
    if pixels not in PLAIN_FORMATS:
        raise PictureNotPlain(f"the pixels are stored as {pixels}")
    if frame.rotation:
        raise PictureNotPlain(f"the pictures are shown rotated by {frame.rotation} degrees")


def _add_stream(
    writer: OutputContainer, frame: VideoFrame, rate: Fraction, encoder: X264 | Nvenc
) -> VideoStream:
    if isinstance(encoder, X264):
        stream = writer.add_stream("libx264", rate=rate)
        stream.options = {"preset": encoder.preset, "crf": str(encoder.crf)}
        stream.codec_context.thread_count = encoder.threads
    else:
        stream = writer.add_stream("h264_nvenc", rate=rate)
        stream.options = {
            "preset": encoder.preset,
            "tune": "hq",
            "rc": "vbr",
            "cq": str(encoder.cq),
            "b": "0",
            "bf": "0",
        }
    stream.width, stream.height = frame.width, frame.height
    stream.pix_fmt = frame.format.name
    for tag in COLOR_TAGS:
        setattr(stream.codec_context, tag, getattr(frame, tag))
    return stream


def copy_frames(
    source: Path,
    indices: Sequence[int],
    output: Path,
    *,
    source_fps: float,
    fps: float,
    encoder: X264 | Nvenc,
    resampling: Resampling | None = None,
    on_frame: Callable[[], None] | None = None,
) -> None:
    """Write the frames ``indices`` of ``source`` as an H.264 video of ``fps`` without sound.

    The new pixels are square. A source with others is copied pixel by pixel all the same.

    Args:
        indices: Frame numbers that never decrease. A repeated one is shown again.
        source_fps: Constant frame rate of the source. The number of a frame follows from
            its presentation time, counted from the first one.
        resampling: Draws every picture anew. Without it the pixels stay as they are.
        on_frame: Called after every written frame. An exception ends the copy.

    Raises:
        PictureNotPlain: The source is stored rotated or not in 8 bit 4:2:0, so a copy
            would have other pixels than the picture. Nothing has been written.
        VideoReadError: The source has no picture for one of the frames.
        GpuVideoUnavailable: The GPU cannot decode this kind of video, or
            (:class:`~src.utils.video.gpu.GpuVideoMemoryTaken`) has no room to draw.
        av.FFmpegError: The decoder or the encoder failed.
    """
    if not indices or indices[0] < 0 or any(a > b for a, b in pairwise(indices)):
        raise ValueError("indices must be frame numbers that never decrease")
    source_rate = Fraction(source_fps).limit_denominator(1_000_000)
    rate = Fraction(fps).limit_denominator(1_000_000)
    redraw: CpuResampler | GpuResampler | None = None
    if resampling is not None:
        on_gpu = isinstance(encoder, Nvenc)
        redraw = GpuResampler(resampling) if on_gpu else CpuResampler(resampling)
    with _open_source(source, encoder) as reader:
        video = reader.streams.video[0]
        if video.time_base is None:
            raise VideoReadError(f"No time base: {source}")
        start = video.start_time or 0
        before = max(indices[0] - MAX_REORDERED, 0) / source_rate
        reader.seek(start + int(before / video.time_base), stream=video)
        frames = reader.decode(video)
        with av.open(str(output), "w") as writer:
            stream: VideoStream | None = None
            written = 0
            for frame in frames:
                if frame.pts is None:
                    raise VideoReadError(f"A frame has no presentation time: {source}")
                index = round((frame.pts - start) * video.time_base * source_rate)
                if index < indices[written]:
                    continue
                if index > indices[written]:
                    break
                if stream is None:
                    _require_plain(frame)
                if redraw is not None:
                    frame = redraw(frame)
                if stream is None:
                    stream = _add_stream(writer, frame, rate, encoder)
                # The encoder decides anew where its key frames are.
                frame.pict_type = PictureType.NONE
                while written < len(indices) and indices[written] == index:
                    frame.pts, frame.time_base = written, 1 / rate
                    writer.mux(stream.encode(frame))
                    written += 1
                    if on_frame is not None:
                        on_frame()
                if written == len(indices):
                    break
            if stream is None or written < len(indices):
                raise VideoReadError(f"Frame {indices[written]} is missing in {source}")
            writer.mux(stream.encode())


__all__ = ["Nvenc", "PictureNotPlain", "X264", "copy_frames"]
