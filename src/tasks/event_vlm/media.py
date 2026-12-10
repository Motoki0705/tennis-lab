"""Materialize closed-GOP, original-grid MP4 windows and verify their PTS."""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterable, Iterator
from fractions import Fraction
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import av
from av.video.frame import PictureType, VideoFrame
from av.video.stream import VideoStream

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file, verify_file
from src.tasks.base.annotation.media import (
    Timeline,
    decode_range,
    encode_video,
    probe_video,
)
from src.tasks.event_vlm.schema import (
    Asset,
    FrameClock,
    PresentationClock,
    Ratio,
    Size,
    WindowView,
)
from src.tasks.event_vlm.sources import SourceView, within
from src.utils.data.verification import FileVersion, file_version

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
    *,
    presentation_clock: PresentationClock | None = None,
) -> SourceView:
    path = within(root, video.path)
    if presentation_clock is not None:
        _verified_timeline(path, presentation_clock, size, frames)
        return SourceView(camera_id, video, presentation_clock, size)
    with av.open(str(path)) as container:
        clock = video_clock(_video_stream(container), fps, size, frames)
    return SourceView(camera_id, video, clock, size)


def _decoded_clock(timeline: Timeline) -> PresentationClock:
    return PresentationClock(
        time_base=_fraction_pair(timeline.time_base),
        frame_pts=timeline.pts,
        last_duration=timeline.durations[-1],
    )


def _verified_timeline(
    path: Path, expected: PresentationClock, size: Size, frames: int
) -> Timeline:
    timeline = probe_video(path)
    if (timeline.width, timeline.height, len(timeline.pts)) != (
        *size,
        frames,
    ) or not expected.same_timing(_decoded_clock(timeline)):
        raise ValueError(
            f"Decoded media disagrees with the declared presentation clock: {path}"
        )
    return timeline


def decoded_frame_index(frame: VideoFrame, clock: FrameClock, size: Size) -> int:
    """Return the physical index of a decoded frame on the declared PTS grid."""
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
    source_clock: FrameClock,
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
        if video_clock(source_stream, fps, view.size, frames) != source_clock:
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
            if decoded_frame_index(frame, source_clock, view.size) != index:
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


def _window_path(
    output: Path, clip_id: str, view: SourceView, start: int, stop: int
) -> Path:
    return output / "media" / clip_id / f"{start}-{stop}" / f"{view.camera_id}.mp4"


def _window_view(
    root: Path, path: Path, view: SourceView, clock: FrameClock | PresentationClock
) -> WindowView:
    return WindowView(
        camera_id=view.camera_id,
        source=view.video,
        source_clock=view.clock,
        size=view.size,
        video=Asset(path=path.relative_to(root).as_posix(), sha256=sha256_file(path)),
        window_clock=clock,
    )


def _presentation_windows(
    source: Path,
    output: Path,
    clip_id: str,
    view: SourceView,
    clock: PresentationClock,
    fps: Ratio,
    frames: int,
    spans: tuple[Span, ...],
    version: FileVersion,
) -> dict[Span, WindowView]:
    timeline = _verified_timeline(source, clock, view.size, frames)
    windows = {}
    with TemporaryDirectory(dir=output, prefix=".encode-pts-") as directory:
        staged = Path(directory) / "window.mp4"
        for start, stop in spans:
            expected = clock.window(start, stop)
            decoded = decode_range(source, timeline, start, stop)
            encode_video(
                staged,
                width=view.size[0],
                height=view.size[1],
                time_base=Fraction(*clock.time_base),
                rate=Fraction(*fps),
                frames=(
                    (frame, expected.pts(index), expected.duration(index))
                    for index, frame in enumerate(decoded)
                ),
                crf=int(ENCODER["crf"]),
                preset=ENCODER["preset"],
            )
            actual = _verified_timeline(staged, expected, view.size, stop - start)
            if file_version(source) != version:
                raise ValueError(f"Media changed while decoding {view.video.path}")
            path = _window_path(output, clip_id, view, start, stop)
            path.parent.mkdir(parents=True, exist_ok=True)
            staged.replace(path)
            windows[start, stop] = _window_view(
                output, path, view, _decoded_clock(actual)
            )
    return windows


def _presentation_packets(
    reader: av.container.InputContainer, stream: VideoStream
) -> Iterator[av.Packet]:
    return (packet for packet in reader.demux(stream) if packet.size > 0)


def _check_presentation_packet(
    packet: av.Packet, clock: PresentationClock, index: int
) -> None:
    base = packet.time_base
    expected_base = Fraction(*clock.time_base)
    if (
        base is None
        or packet.pts is None
        or packet.dts != packet.pts
        or packet.pts * base != clock.pts(index) * expected_base
        or packet.duration * base != clock.duration(index) * expected_base
        or (index == 0 and not packet.is_keyframe)
    ):
        raise ValueError(f"Encoded presentation packet disagrees at frame {index}")


def _cut_presentation_gop(
    encoded: Path,
    path: Path,
    view: SourceView,
    sequence: PresentationClock,
    start: int,
    stop: int,
) -> PresentationClock:
    expected = sequence.window(start, stop)
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(encoded)) as reader:
        source = _video_stream(reader)
        if source.time_base is None:
            raise ValueError("Encoded video lacks a time base")
        offset = sequence.pts(start) * Fraction(*sequence.time_base) / source.time_base
        if offset.denominator != 1:
            raise ValueError("Encoded video cannot represent the cut point")
        reader.seek(int(offset), stream=source, backward=True, any_frame=False)
        options = {
            "video_track_timescale": str(source.time_base.denominator),
            "movflags": "faststart",
        }
        with av.open(str(path), "w", options=options) as writer:
            stream = writer.add_stream_from_template(source)
            stream.time_base = source.time_base
            packets = islice(_presentation_packets(reader, source), stop - start)
            for index, packet in zip(range(start, stop), packets, strict=True):
                if index == start and not packet.is_keyframe:
                    raise ValueError("The window must start on an independent frame")
                _check_presentation_packet(packet, sequence, index)
                assert packet.pts is not None
                packet.pts = packet.dts = packet.pts - int(offset)
                packet.stream = stream
                writer.mux(packet)
    with av.open(str(path)) as reader:
        stream = _video_stream(reader)
        if (stream.width, stream.height, stream.frames) != (*view.size, stop - start):
            raise ValueError("Remuxed video dimensions or frame count changed")
        for index, packet in zip(
            range(stop - start), _presentation_packets(reader, stream), strict=True
        ):
            _check_presentation_packet(packet, expected, index)
    return expected


def materialize_presentation_frames(
    output: Path,
    clip_id: str,
    view: SourceView,
    fps: Ratio,
    spans: Iterable[Span],
    read_frame: Callable[[int], VideoFrame],
) -> dict[Span, WindowView]:
    """Encode an ordered frame source once, then remux cuts at forced IDRs."""
    source = view.clock
    unique = tuple(sorted(set(spans)))
    if (
        not isinstance(source, PresentationClock)
        or not unique
        or any(not 0 <= start < stop <= len(source.frame_pts) for start, stop in unique)
    ):
        raise ValueError("Require nonempty windows on a presentation clock")
    first, last = unique[0][0], max(stop for _, stop in unique)
    sequence = source.window(first, last)
    keyframe_pts = frozenset(sequence.pts(start - first) for start, _ in unique)
    with TemporaryDirectory(dir=output, prefix=".gop-") as directory:
        encoded = Path(directory) / "source.mp4"
        encode_video(
            encoded,
            width=view.size[0],
            height=view.size[1],
            time_base=Fraction(*sequence.time_base),
            rate=Fraction(*fps),
            frames=(
                (read_frame(first + i), pts, sequence.duration(i))
                for i, pts in enumerate(sequence.frame_pts)
            ),
            crf=int(ENCODER["crf"]),
            preset=ENCODER["preset"],
            keyframe_pts=keyframe_pts,
        )
        windows = {}
        for start, stop in unique:
            path = _window_path(output, clip_id, view, start, stop)
            clock = _cut_presentation_gop(
                encoded, path, view, sequence, start - first, stop - first
            )
            windows[start, stop] = _window_view(output, path, view, clock)
    return windows


def materialize_view(
    input_root: Path,
    output_root: Path,
    clip_id: str,
    view: SourceView,
    fps: Ratio,
    frames: int,
    spans: Iterable[Span],
) -> dict[Span, WindowView]:
    """Cut native spans with independently decodable starts and preserved PTS."""
    unique = tuple(sorted(set(spans)))
    if not unique or any(not 0 <= start < stop <= frames for start, stop in unique):
        raise ValueError("Require nonempty native windows within the clip")
    source = within(input_root, view.video.path)
    version = file_version(source)
    verify_file(source, view.video.sha256)
    if file_version(source) != version:
        raise ValueError(f"Media changed while verifying {view.video.path}")
    clock = view.clock
    if isinstance(clock, PresentationClock):
        return _presentation_windows(
            source, output_root, clip_id, view, clock, fps, frames, unique, version
        )
    windows = {}
    with TemporaryDirectory(dir=output_root, prefix=".encode-") as directory:
        temporary = Path(directory) / "cut-points.mp4"
        _encode_cut_points(source, view, clock, fps, frames, unique, temporary)
        if file_version(source) != version:
            raise ValueError(f"Media changed while decoding {view.video.path}")
        origin = unique[0][0]
        for start, stop in unique:
            path = _window_path(output_root, clip_id, view, start, stop)
            window_clock = _remux(
                temporary, path, start - origin, stop - start, fps, view.size
            )
            windows[start, stop] = _window_view(output_root, path, view, window_clock)
    return windows


def iter_presentation_frames(
    path: Path, timeline: Timeline, indices: tuple[int, ...]
) -> Generator[VideoFrame, None, None]:
    if not indices or tuple(sorted(set(indices))) != indices:
        raise ValueError("Selected presentation frames must be sorted and unique")
    wanted = set(indices)
    for index, frame in enumerate(
        decode_range(path, timeline, indices[0], indices[-1] + 1), start=indices[0]
    ):
        if index in wanted:
            yield frame


def iter_selected_frames(
    path: Path,
    view: WindowView,
    fps: Ratio,
    total_frames: int,
    indices: tuple[int, ...],
) -> Generator[VideoFrame, None, None]:
    """Decode the selected original-grid offsets from the saved window."""
    if isinstance(view.window_clock, PresentationClock):
        timeline = _verified_timeline(path, view.window_clock, view.size, total_frames)
        yield from iter_presentation_frames(path, timeline, indices)
        return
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
            index = decoded_frame_index(frame, clock, view.size)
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
