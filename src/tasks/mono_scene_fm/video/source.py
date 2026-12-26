"""The working copy of one video: 1920x1080, constant rate, PTS in 1/60000 s.

Every observation stage of match_001 reads 1920x1080 pictures. A smaller 16:9 video is
enlarged here once, so that no stage has a second rule for its size. Nothing is
sharpened and no frame is added.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.io import save_json

from ..features.inputs import Row
from ..generate_dataset.inputs import SOURCE_SIZE, TIME_BASE, Arrays
from ..web.build import timetable

VIDEO, RECORD = "video.mp4", "video.json"
COLOURS = ("colorspace", "color_range", "color_primaries", "color_trc")


def enlarge(planes: NDArray[np.uint8], size: tuple[int, int]) -> NDArray[np.uint8]:
    """One planar yuv420p picture of ``size`` at 1920x1080, half-pixel convention."""
    width, height = size
    chroma = planes[height:].reshape(2, height // 2, width // 2)
    big = [cv2.resize(planes[:height], SOURCE_SIZE, interpolation=cv2.INTER_CUBIC)]
    half = (SOURCE_SIZE[0] // 2, SOURCE_SIZE[1] // 2)
    big += [cv2.resize(p, half, interpolation=cv2.INTER_CUBIC) for p in chroma]
    rows = [np.asarray(p, np.uint8).reshape(-1, SOURCE_SIZE[0]) for p in big]
    return np.concatenate(rows)


def write(video: Path, output: Path) -> Row:
    times: list[Fraction] = []
    with av.open(str(video)) as reader, av.open(str(output), "w") as writer:
        (source,) = reader.streams.video
        size, rate = (source.width, source.height), source.average_rate
        if (
            rate is None
            or size[0] * 9 != size[1] * 16
            or size[0] > SOURCE_SIZE[0]
            or source.pix_fmt != "yuv420p"
        ):
            raise ValueError(f"Expected 16:9 yuv420p up to 1920x1080: {video}")
        stream = writer.add_stream("libx264", rate=rate)
        stream.width, stream.height = SOURCE_SIZE
        stream.pix_fmt = "yuv420p"
        stream.options = dict(crf="12", preset="veryfast")
        stream.time_base = stream.codec_context.time_base = Fraction(1, TIME_BASE)
        for name in COLOURS:
            value = getattr(source.codec_context, name)
            setattr(stream.codec_context, name, value)
        for frame in reader.decode(source):
            if frame.pts is None or frame.time_base is None:
                raise ValueError(f"Missing presentation time: {video}")
            times.append(frame.pts * frame.time_base)
            planes = enlarge(np.asarray(frame.to_ndarray(), np.uint8), size)
            picture = av.VideoFrame.from_ndarray(planes, format="yuv420p")
            picture.pts = round((times[-1] - times[0]) * TIME_BASE)
            picture.time_base = Fraction(1, TIME_BASE)
            writer.mux(stream.encode(picture))
        writer.mux(stream.encode())
    if len(times) < 2 or any(
        b - a != 1 / Fraction(rate) for a, b in zip(times, times[1:], strict=False)
    ):
        raise ValueError(f"Expected a constant frame rate: {video}")
    return dict(size=list(size), fps=str(rate), num_frames=len(times))


def prepare(video: Path, directory: Path) -> Row:
    directory.mkdir(parents=True)
    pending = directory / f"part-{VIDEO}"
    record = write(video, pending)
    pending.replace(directory / VIDEO)
    record.update(
        schema_version=1,
        source=video.name,
        source_sha256=file_sha256(video),
        sha256=file_sha256(directory / VIDEO),
    )
    save_json(record, directory / RECORD)
    Video(directory).timetable()
    return record


class Video:
    """A prepared directory. The file is checked against its record."""

    def __init__(self, directory: Path):
        self.record: Row = FileRef(
            directory / RECORD, file_sha256(directory / RECORD)
        ).read_json()
        self.file = FileRef(directory / VIDEO, self.record["sha256"])
        self.count = int(self.record["num_frames"])
        self.fps = Fraction(self.record["fps"])

    def pts(self) -> NDArray[np.int64]:
        with av.open(str(self.file.verify())) as container:
            (stream,) = container.streams.video
            if (
                (stream.width, stream.height) != SOURCE_SIZE
                or stream.time_base != Fraction(1, TIME_BASE)
                or stream.codec.name != "h264"
            ):
                raise ValueError(f"Unexpected video stream: {self.file.path}")
            found = [p.pts for p in container.demux(stream) if p.size]
        times: NDArray[np.int64] = np.sort(np.array(found, np.int64))
        if len(times) != self.count:
            raise ValueError(f"Incomplete video: {self.file.path}")
        return times

    def timetable(self) -> Arrays:
        """The 30 Hz times of the Web clips: the nearest native frame."""
        return timetable(self.pts(), Fraction(1, TIME_BASE), self.fps)
