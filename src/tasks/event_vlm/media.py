"""Materialize closed-GOP, original-grid MP4 windows and verify their PTS."""

from __future__ import annotations

from collections.abc import Generator, Iterable
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import av
from av.video.frame import PictureType, VideoFrame
from av.video.stream import VideoStream

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file, verify_file
from src.tasks.event_vlm.schema import Asset, FrameClock, Ratio, Size, WindowView
from src.tasks.event_vlm.sources import SourceView, within
from src.utils.data.verification import file_version

ENCODER = {
    "preset": "veryfast",
    "crf": "16",
    "x264-params": "bframes=0:open-gop=0:scenecut=0:keyint=120:min-keyint=1",
}
CODEC_THREADS = 2
Span = tuple[int, int]


def _fraction_pair(value: Fraction) -> Ratio:
    return value.numerator, value.denominator


def video_clock(stream: VideoStream, fps: Ratio, size: Size, frames: int) -> FrameClock:
    period = 1 / Fraction(*fps)
    if (
        stream.average_rate is None
        or Fraction(stream.average_rate) != 1 / period
        or stream.time_base is None
        or stream.start_time is None
        or stream.frames != frames
        or (stream.width, stream.height) != size
    ):
        raise ValueError(
            "Video header disagrees with the declared dimensions, FPS or frame count"
        )
    base = Fraction(stream.time_base)
    ticks = period / base
    if ticks.denominator != 1:
        raise ValueError("Video time base cannot represent the native frame period")
    return FrameClock(
        time_base=_fraction_pair(base), first_pts=stream.start_time, pts_step=int(ticks)
    )


def _video_stream(container: av.container.InputContainer) -> VideoStream:
    if len(container.streams.video) != 1:
        raise ValueError("Expected one video stream per camera file")
    stream: VideoStream = container.streams.video[0]
    stream.codec_context.thread_count = CODEC_THREADS
    return stream


def inspect_view(
    root: Path,
    camera_id: str,
    video: Asset,
    fps: Ratio,
    size: Size,
    frames: int,
) -> SourceView:
    with av.open(str(within(root, video.path))) as container:
        clock = video_clock(_video_stream(container), fps, size, frames)
    return SourceView(camera_id, video, clock, size)


def _pts_index(frame: VideoFrame, clock: FrameClock, size: Size) -> int:
    if (
        frame.pts is None
        or frame.time_base is None
        or (frame.width, frame.height) != size
    ):
        raise ValueError("Decoded frame is missing PTS or has changed dimensions")
    pts = frame.pts * Fraction(frame.time_base) / Fraction(*clock.time_base)
    index = (pts - clock.first_pts) / clock.pts_step
    if index.denominator != 1:
        raise ValueError("Decoded frame PTS is off the declared grid")
    return int(index)


def _encode_cut_points(
    source: Path,
    view: SourceView,
    fps: Ratio,
    frames: int,
    spans: tuple[Span, ...],
    temporary: Path,
) -> None:
    cut_points = {start for start, _ in spans}
    start, stop = min(cut_points), max(stop for _, stop in spans)
    period = 1 / Fraction(*fps)
    with (
        av.open(str(source)) as reader,
        av.open(
            str(temporary),
            "w",
            options={"video_track_timescale": str(fps[0])},
        ) as writer,
    ):
        source_stream = _video_stream(reader)
        if video_clock(source_stream, fps, view.size, frames) != view.clock:
            raise ValueError("Source PTS changed between inspection and encoding")
        stream = writer.add_stream(
            "libx264", rate=Fraction(*fps), options=ENCODER.copy()
        )
        stream.width, stream.height = view.size
        stream.pix_fmt = "yuv420p"
        stream.codec_context.thread_count = CODEC_THREADS
        stream.codec_context.time_base = period
        stream.time_base = Fraction(1, fps[0])
        stream.codec_context.color_range = source_stream.codec_context.color_range
        stream.codec_context.colorspace = source_stream.codec_context.colorspace
        stream.codec_context.color_primaries = (
            source_stream.codec_context.color_primaries
        )
        stream.codec_context.color_trc = source_stream.codec_context.color_trc
        if source_stream.sample_aspect_ratio is not None:
            stream.codec_context.sample_aspect_ratio = source_stream.sample_aspect_ratio
        count = 0
        for index, frame in enumerate(reader.decode(source_stream)):
            if _pts_index(frame, view.clock, view.size) != index:
                raise ValueError(
                    f"Source frame/PTS discontinuity in {source} at {index}"
                )
            count = index + 1
            if not start <= index < stop:
                continue
            frame = frame.reformat(format="yuv420p")
            frame.pts, frame.time_base = index - start, period
            frame.pict_type = PictureType.I if index in cut_points else PictureType.NONE
            writer.mux(stream.encode(frame))
        if count != frames:
            raise ValueError(
                f"Source decoded {count} frames, expected {frames}: {source}"
            )
        writer.mux(stream.encode())


def _remux(
    temporary: Path,
    path: Path,
    start: int,
    frames: int,
    fps: Ratio,
    size: Size,
) -> FrameClock:
    base = Fraction(1, fps[0])
    ticks = fps[1]
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        av.open(str(temporary)) as reader,
        av.open(
            str(path),
            "w",
            options={"video_track_timescale": str(fps[0]), "movflags": "faststart"},
        ) as writer,
    ):
        video = _video_stream(reader)
        if video.time_base != base:
            raise ValueError("Encoded GOP stream PTS uses the wrong time base")
        reader.seek(start * ticks, backward=True, any_frame=False, stream=video)
        stream = writer.add_stream_from_template(video)
        stream.time_base = base
        copied = 0
        for packet in reader.demux(video):
            if (
                packet.pts != (start + copied) * ticks
                or packet.pts != packet.dts
                or packet.duration != ticks
                or (copied == 0 and not packet.is_keyframe)
            ):
                raise ValueError(
                    "Encoded GOP cannot be cut on the exact independent frame"
                )
            packet.pts = packet.dts = copied * ticks
            packet.stream = stream
            writer.mux(packet)
            copied += 1
            if copied == frames:
                break
        if copied != frames:
            raise ValueError("Encoded GOP stream ended before the requested window")
    with av.open(str(path)) as reader:
        clock = video_clock(_video_stream(reader), fps, size, frames)
    if clock.first_pts != 0:
        raise ValueError("Window PTS must start at zero")
    return clock


def materialize_view(
    input_root: Path,
    output_root: Path,
    clip_id: str,
    view: SourceView,
    fps: Ratio,
    frames: int,
    spans: Iterable[Span],
) -> dict[Span, WindowView]:
    """Encode this camera once and use its IDR frames to cut the requested spans."""
    unique = tuple(sorted(set(spans)))
    if not unique or any(not 0 <= start < stop <= frames for start, stop in unique):
        raise ValueError("Require nonempty native windows within the clip")
    source = within(input_root, view.video.path)
    version = file_version(source)
    verify_file(source, view.video.sha256)
    if file_version(source) != version:
        raise ValueError(f"Media changed while verifying {view.video.path}")
    windows = {}
    with TemporaryDirectory(dir=output_root, prefix=".encode-") as directory:
        temporary = Path(directory) / "cut-points.mp4"
        _encode_cut_points(source, view, fps, frames, unique, temporary)
        if file_version(source) != version:
            raise ValueError(f"Media changed while decoding {view.video.path}")
        origin = unique[0][0]
        for start, stop in unique:
            path = (
                output_root
                / "media"
                / clip_id
                / f"{start}-{stop}"
                / f"{view.camera_id}.mp4"
            )
            clock = _remux(
                temporary, path, start - origin, stop - start, fps, view.size
            )
            windows[start, stop] = WindowView(
                camera_id=view.camera_id,
                source=view.video,
                source_clock=view.clock,
                size=view.size,
                video=Asset(
                    path=path.relative_to(output_root).as_posix(),
                    sha256=sha256_file(path),
                ),
                window_clock=clock,
            )
    return windows


def iter_selected_frames(
    path: Path,
    view: WindowView,
    fps: Ratio,
    total_frames: int,
    indices: tuple[int, ...],
) -> Generator[VideoFrame, None, None]:
    """Decode the selected original-grid offsets from the saved window."""
    with av.open(str(path)) as reader:
        stream = _video_stream(reader)
        clock = video_clock(stream, fps, view.size, total_frames)
        if clock != view.window_clock or clock.first_pts != 0:
            raise ValueError("Saved media header disagrees with the window record")
        reader.seek(
            clock.pts(indices[0]), backward=True, any_frame=False, stream=stream
        )
        wanted = iter(indices)
        target = next(wanted, None)
        previous: int | None = None
        for decoded in reader.decode(stream):
            frame = cast(VideoFrame, decoded)
            index = _pts_index(frame, clock, view.size)
            if not 0 <= index < total_frames or (
                previous is not None and index != previous + 1
            ):
                raise ValueError("Saved window has a frame/PTS discontinuity")
            if target is None or index > target:
                break
            if index == target:
                yield frame
                target = next(wanted, None)
                if target is None:
                    return
            previous = index
    raise ValueError("Saved window did not decode every selected frame")
