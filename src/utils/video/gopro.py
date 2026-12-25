"""Read and join the MP4 chapters that a GoPro writes for one recording.

A HERO5 starts a new file about every 4 GB. :func:`join_chapters` puts the
files of one recording back together without re-encoding: a new header, the
untouched media data of every chapter, and one rebuilt index. Players therefore
see a single recording whose frames follow each other without a gap.
"""

from __future__ import annotations

import hashlib
import os
import struct
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

_MP4_EPOCH = datetime(1904, 1, 1, tzinfo=UTC)
# "GoPro SOS" holds repair data tied to the positions in the original file.
_POSITION_BOUND_FORMATS = {b"fdsc"}
_COPY_BYTES = 1 << 20
_UINT32_MAX = 0xFFFFFFFF


class Mp4LayoutError(ValueError):
    """The file is not laid out like a complete GoPro recording."""


class MediaSource(Protocol):
    """A readable video file, wherever it is stored."""

    @property
    def name(self) -> str: ...

    @property
    def size(self) -> int: ...

    def read(self, offset: int, length: int) -> bytes:
        """Return exactly ``length`` bytes."""
        ...

    def stream(self, offset: int, length: int) -> Iterator[bytes]:
        """Yield exactly ``length`` bytes in blocks."""
        ...


@dataclass(frozen=True)
class LocalMedia:
    """A video on a mounted file system."""

    path: Path

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def size(self) -> int:
        return self.path.stat().st_size

    def read(self, offset: int, length: int) -> bytes:
        return b"".join(self.stream(offset, length))

    def stream(self, offset: int, length: int) -> Iterator[bytes]:
        with self.path.open("rb", buffering=0) as stream:
            stream.seek(offset)
            while length:
                block = stream.read(min(_COPY_BYTES, length))
                if not block:
                    raise OSError(f"{self.path}: the file ended early")
                yield block
                length -= len(block)


@dataclass(frozen=True)
class GpsTimes:
    """Satellite time of every telemetry payload that had a position fix."""

    local_sec: NDArray[np.float64]
    utc_sec: NDArray[np.float64]


@dataclass(frozen=True)
class _Track:
    raw: bytes  # The complete ``trak`` payload.
    handler: bytes
    sample_format: bytes
    description: bytes
    timescale: int
    duration: int
    time_to_sample: NDArray[np.uint32]  # count, delta
    composition: NDArray[np.uint32] | None  # count, offset
    sync_samples: NDArray[np.uint32] | None
    sizes: NDArray[np.uint32]
    sample_to_chunk: NDArray[np.uint32]  # first chunk, samples, description
    chunk_offsets: NDArray[np.uint64]


@dataclass(frozen=True)
class Chapter:
    """Index of one MP4 file. The media data itself stays where it is."""

    source: MediaSource
    size: int
    ftyp: bytes
    moov: bytes
    media_offset: int
    media_size: int
    timescale: int
    duration: int
    created: datetime
    camera_mark: str
    tracks: tuple[_Track, ...]

    @property
    def duration_sec(self) -> float:
        return self.duration / self.timescale

    @property
    def video_sec(self) -> float:
        video = self.track(b"vide")
        return video.duration / video.timescale

    def track(self, handler: bytes) -> _Track:
        for track in self.tracks:
            if track.handler == handler:
                return track
        raise Mp4LayoutError(f"{self.source.name}: no {handler.decode()} track")


def _boxes(data: bytes) -> Iterator[tuple[bytes, bytes]]:
    position = 0
    while position + 8 <= len(data):
        size, kind = struct.unpack_from(">I4s", data, position)
        if size < 8 or position + size > len(data):
            raise Mp4LayoutError(f"damaged box at {position}")
        yield kind, data[position + 8 : position + size]
        position += size


def _child(data: bytes, kind: bytes) -> bytes:
    for name, payload in _boxes(data):
        if name == kind:
            return payload
    raise Mp4LayoutError(f"missing {kind.decode('latin1')}")


def _box(kind: bytes, *payload: bytes) -> bytes:
    body = b"".join(payload)
    return struct.pack(">I4s", 8 + len(body), kind) + body


def _table(payload: bytes, columns: int) -> NDArray[np.uint32]:
    count = struct.unpack_from(">I", payload, 4)[0]
    values = np.frombuffer(payload, dtype=">u4", count=count * columns, offset=8)
    return values.astype(np.uint32).reshape(count, columns)


def _table_box(kind: bytes, table: NDArray[np.uint32]) -> bytes:
    return _box(
        kind, struct.pack(">II", 0, table.shape[0]), table.astype(">u4").tobytes()
    )


def _read_track(raw: bytes) -> _Track:
    mdia = _child(raw, b"mdia")
    mdhd = _child(mdia, b"mdhd")
    if mdhd[0] != 0:
        raise Mp4LayoutError("unsupported mdhd version")
    timescale, duration = struct.unpack_from(">II", mdhd, 12)
    stbl = dict(_boxes(_child(_child(mdia, b"minf"), b"stbl")))
    try:
        description = stbl[b"stsd"]
        fixed, count = struct.unpack_from(">II", stbl[b"stsz"], 4)
        sizes = (
            np.full(count, fixed, dtype=np.uint32)
            if fixed
            else np.frombuffer(stbl[b"stsz"], ">u4", count, 12).astype(np.uint32)
        )
        if b"stco" in stbl:
            chunks = _table(stbl[b"stco"], 1)[:, 0].astype(np.uint64)
        else:
            entries = struct.unpack_from(">I", stbl[b"co64"], 4)[0]
            chunks = np.frombuffer(stbl[b"co64"], ">u8", entries, 8).astype(np.uint64)
        return _Track(
            raw=raw,
            handler=_child(mdia, b"hdlr")[8:12],
            sample_format=description[12:16],
            description=description,
            timescale=timescale,
            duration=duration,
            time_to_sample=_table(stbl[b"stts"], 2),
            composition=_table(stbl[b"ctts"], 2) if b"ctts" in stbl else None,
            sync_samples=_table(stbl[b"stss"], 1)[:, 0] if b"stss" in stbl else None,
            sizes=sizes,
            sample_to_chunk=_table(stbl[b"stsc"], 3),
            chunk_offsets=chunks,
        )
    except KeyError as error:
        raise Mp4LayoutError(f"missing {error.args[0].decode('latin1')}") from error


def read_chapter(source: MediaSource) -> Chapter:
    """Read the index of one GoPro file; a file that was not closed is an error."""
    end = source.size
    ftyp = moov = None
    media: tuple[int, int] | None = None
    position = 0
    while position + 8 <= end:
        lead = source.read(position, min(16, end - position))
        size, kind = struct.unpack_from(">I4s", lead)
        header = 8
        if size == 1 and len(lead) == 16:
            size, header = struct.unpack_from(">Q", lead, 8)[0], 16
        elif size == 0:
            size = end - position
        if size < header or position + size > end:
            raise Mp4LayoutError(f"{source.name}: the file is cut off")
        if kind == b"mdat":
            if media is not None:
                raise Mp4LayoutError(f"{source.name}: more than one mdat")
            media = position + header, size - header
        elif kind == b"moov":
            moov = source.read(position + header, size - header)
        elif kind == b"ftyp":
            ftyp = source.read(position, size)
        position += size
    if moov is None or ftyp is None or media is None:
        raise Mp4LayoutError(f"{source.name}: the recording was not closed properly")
    try:
        mvhd = _child(moov, b"mvhd")
        if mvhd[0] != 0:
            raise Mp4LayoutError("unsupported mvhd version")
        created, _, timescale, duration = struct.unpack_from(">IIII", mvhd, 4)
        tracks = tuple(
            track
            for track in (_read_track(raw) for k, raw in _boxes(moov) if k == b"trak")
            if track.sample_format not in _POSITION_BOUND_FORMATS
        )
        mark = _child(_child(moov, b"udta"), b"CAME").hex()
    except (Mp4LayoutError, struct.error) as error:
        raise Mp4LayoutError(f"{source.name}: {error}") from error
    return Chapter(
        source=source,
        size=end,
        ftyp=ftyp,
        moov=moov,
        media_offset=media[0],
        media_size=media[1],
        timescale=timescale,
        duration=duration,
        created=_MP4_EPOCH + timedelta(seconds=created),
        camera_mark=mark,
        tracks=tracks,
    )


def _merge_runs(tables: Sequence[NDArray[np.uint32]]) -> NDArray[np.uint32]:
    """Concatenate run-length tables and merge equal neighbours."""
    merged: list[list[int]] = []
    for count, value in np.concatenate(tables).tolist():
        if merged and merged[-1][1] == value:
            merged[-1][0] += count
        else:
            merged.append([count, value])
    return np.array(merged, dtype=np.uint32).reshape(-1, 2)


def _patched(payload: bytes, offset: int, value: int) -> bytes:
    if not 0 <= value <= _UINT32_MAX:
        raise Mp4LayoutError("the recording is too long for this index")
    return payload[:offset] + struct.pack(">I", value) + payload[offset + 4 :]


def _sample_table(
    tracks: Sequence[_Track], chapters: Sequence[Chapter], bases: Sequence[int]
) -> bytes:
    first = tracks[0]
    parts = [
        _box(b"stsd", first.description),
        _table_box(b"stts", _merge_runs([track.time_to_sample for track in tracks])),
    ]
    compositions = [t.composition for t in tracks if t.composition is not None]
    syncs = [t.sync_samples for t in tracks if t.sync_samples is not None]
    if len(compositions) not in (0, len(tracks)) or len(syncs) not in (0, len(tracks)):
        raise Mp4LayoutError("a sample table is missing in one chapter")
    if compositions:
        parts.append(_table_box(b"ctts", np.concatenate(compositions)))

    samples = np.cumsum([0, *(track.sizes.size for track in tracks)])
    chunks = np.cumsum([0, *(track.chunk_offsets.size for track in tracks)])
    sample_to_chunk = []
    offsets = []
    for index, (track, chapter) in enumerate(zip(tracks, chapters, strict=True)):
        shifted = track.sample_to_chunk.copy()
        shifted[:, 0] += np.uint32(chunks[index])
        sample_to_chunk.append(shifted)
        start = track.chunk_offsets.astype(np.int64) - chapter.media_offset
        if start.size and (start.min() < 0 or start.max() >= chapter.media_size):
            raise Mp4LayoutError(
                f"{chapter.source.name}: a chunk lies outside the media data"
            )
        offsets.append((start + bases[index]).astype(np.uint64))
    parts.append(_table_box(b"stsc", np.concatenate(sample_to_chunk)))
    sizes = np.concatenate([track.sizes for track in tracks])
    parts.append(
        _box(
            b"stsz",
            struct.pack(">III", 0, 0, sizes.size),
            sizes.astype(">u4").tobytes(),
        )
    )
    joined = np.concatenate(offsets)
    parts.append(
        _box(
            b"co64", struct.pack(">II", 0, joined.size), joined.astype(">u8").tobytes()
        )
    )
    if syncs:
        shifted_syncs = [s + np.uint32(samples[i]) for i, s in enumerate(syncs)]
        parts.append(_table_box(b"stss", np.concatenate(shifted_syncs)[:, None]))
    return b"".join(parts)


def _telemetry_like_video(chapter: Chapter, track: _Track) -> _Track:
    """End the telemetry with the last picture of its chapter.

    It runs about 8 ms longer. Without this, every chapter would move it
    further away from the pictures it belongs to.
    """
    excess = track.duration - round(chapter.video_sec * track.timescale)
    table = track.time_to_sample
    last = int(table[-1, 1]) - excess
    if last <= 0:
        raise Mp4LayoutError(f"{chapter.source.name}: telemetry does not fit the video")
    changed = np.array(
        [*table[:-1].tolist(), [int(table[-1, 0]) - 1, int(table[-1, 1])], [1, last]],
        dtype=np.uint32,
    )
    return replace(
        track,
        time_to_sample=changed[changed[:, 0] > 0],
        duration=track.duration - excess,
    )


def _joined_track(
    index: int, chapters: Sequence[Chapter], bases: Sequence[int], movie_duration: int
) -> bytes:
    tracks = [chapter.tracks[index] for chapter in chapters]
    if tracks[0].sample_format == b"gpmd":
        tracks[:-1] = [
            _telemetry_like_video(chapter, track)
            for chapter, track in zip(chapters[:-1], tracks[:-1], strict=True)
        ]
    first = tracks[0]
    duration = sum(track.duration for track in tracks)
    presented = duration * chapters[0].timescale // first.timescale
    if presented > movie_duration:
        raise Mp4LayoutError("a track is longer than the recording")
    table = _sample_table(tracks, chapters, bases)

    def rebuilt(data: bytes, change: Callable[[bytes, bytes], bytes]) -> bytes:
        return b"".join(_box(kind, change(kind, body)) for kind, body in _boxes(data))

    def edit(kind: bytes, body: bytes) -> bytes:
        if kind != b"elst" or struct.unpack_from(">I4xI", body, 4) != (1, 0):
            raise Mp4LayoutError("unexpected edit list")
        return _patched(body, 8, presented)

    def media_information(kind: bytes, body: bytes) -> bytes:
        return table if kind == b"stbl" else body

    def media(kind: bytes, body: bytes) -> bytes:
        if kind == b"mdhd":
            return _patched(body, 16, duration)
        return rebuilt(body, media_information) if kind == b"minf" else body

    def track_box(kind: bytes, body: bytes) -> bytes:
        if kind == b"tkhd":
            return _patched(body, 20, presented)
        if kind == b"edts":
            return rebuilt(body, edit)
        return rebuilt(body, media) if kind == b"mdia" else body

    return _box(b"trak", rebuilt(first.raw, track_box))


@dataclass(frozen=True)
class JoinedRecording:
    """One recording as a single MP4, described but not yet written."""

    chapters: tuple[Chapter, ...]
    header: bytes
    index: bytes

    @property
    def size(self) -> int:
        media = sum(chapter.media_size for chapter in self.chapters)
        return len(self.header) + media + len(self.index)

    @property
    def video_sec(self) -> float:
        return sum(chapter.video_sec for chapter in self.chapters)

    def write(self, target: Path, on_progress: Callable[[int], None]) -> str:
        """Write the recording to a new file and return the MD5 of what was written."""
        digest = hashlib.md5(usedforsecurity=False)
        with target.open("xb") as output:

            def put(block: bytes) -> None:
                output.write(block)
                digest.update(block)
                on_progress(len(block))

            put(self.header)
            for chapter in self.chapters:
                for block in chapter.source.stream(
                    chapter.media_offset, chapter.media_size
                ):
                    put(block)
            put(self.index)
            output.flush()
            os.fsync(output.fileno())
        return digest.hexdigest()


def join_chapters(chapters: Sequence[Chapter]) -> JoinedRecording:
    """Describe consecutive chapters of one recording as a single MP4."""
    if not chapters:
        raise ValueError("no chapters")
    first = chapters[0]
    for chapter in chapters[1:]:
        same = (
            chapter.camera_mark == first.camera_mark
            and chapter.timescale == first.timescale
            and [t.sample_format for t in chapter.tracks]
            == [t.sample_format for t in first.tracks]
            and all(
                a.timescale == b.timescale
                # The time code track legitimately describes another start.
                and (
                    a.handler not in (b"vide", b"soun")
                    or a.description == b.description
                )
                for a, b in zip(chapter.tracks, first.tracks, strict=True)
            )
        )
        if not same:
            raise Mp4LayoutError(
                f"{chapter.source.name}: recorded with different settings"
            )
    media = sum(chapter.media_size for chapter in chapters)
    header = _header(first, media)
    bases = []
    position = len(header)
    for chapter in chapters:
        bases.append(position)
        position += chapter.media_size
    return JoinedRecording(tuple(chapters), header, _index(chapters, bases))


def _header(first: Chapter, media_size: int) -> bytes:
    return first.ftyp + struct.pack(">I4sQ", 1, b"mdat", 16 + media_size)


def _index(chapters: Sequence[Chapter], bases: Sequence[int]) -> bytes:
    """Write the index for the tracks that the chapters list."""
    first = chapters[0]
    movie_duration = sum(chapter.duration for chapter in chapters)
    kept = {track.raw: index for index, track in enumerate(first.tracks)}
    parts = []
    for kind, body in _boxes(first.moov):
        if kind == b"mvhd":
            parts.append(_box(kind, _patched(body, 16, movie_duration)))
        elif kind == b"trak":
            if body in kept:
                parts.append(_joined_track(kept[body], chapters, bases, movie_duration))
        else:
            parts.append(_box(kind, body))
    return _box(b"moov", *parts)


def _payload_time(payload: bytes) -> float | None:
    """UTC seconds of one telemetry payload, or None without a position fix."""
    fix = 0
    when: float | None = None

    def walk(start: int, stop: int) -> None:
        nonlocal fix, when
        position = start
        while position + 8 <= stop:
            key = payload[position : position + 4]
            kind, size, repeat = struct.unpack_from(">BBH", payload, position + 4)
            length = size * repeat
            body = position + 8
            if body + length > stop:
                return
            if kind == 0 and key[0] != 0:
                walk(body, body + length)
            elif key == b"GPSF":
                fix = struct.unpack_from(">I", payload, body)[0]
            elif key == b"GPSU":
                text = payload[body : body + 16].rstrip(b"\0").decode("ascii")
                moment = datetime.strptime(text[:12], "%y%m%d%H%M%S")
                when = moment.replace(tzinfo=UTC).timestamp() + float(text[12:] or 0)
            position = body + ((length + 3) & ~3)

    walk(0, len(payload))
    return when if fix >= 2 else None


def _chunk_sizes(track: _Track) -> NDArray[np.int64]:
    runs = track.sample_to_chunk.astype(np.int64)
    lengths = np.diff(np.append(runs[:, 0], track.chunk_offsets.size + 1))
    per_chunk: NDArray[np.int64] = np.repeat(runs[:, 1], lengths)
    if per_chunk.sum() != track.sizes.size or (per_chunk <= 0).any():
        raise Mp4LayoutError("the chunks do not add up to the samples")
    starts = np.concatenate([[0], np.cumsum(per_chunk)[:-1]])
    sizes: NDArray[np.int64] = np.add.reduceat(track.sizes.astype(np.int64), starts)
    return sizes


class SideTracks:
    """Pick sound and satellite time out of a file while it is read once.

    They are spread over about 12 GB of pictures. Looking them up one by one
    takes minutes on a hard disk, and the whole file is read anyway to check it.
    """

    def __init__(self, chapter: Chapter) -> None:
        self._chapter = chapter
        self._tracks = [
            track
            for track in chapter.tracks
            if track.handler == b"soun" or track.sample_format == b"gpmd"
        ]
        pieces = [
            (offset, size, index)
            for index, track in enumerate(self._tracks)
            for offset, size in zip(
                track.chunk_offsets.tolist(), _chunk_sizes(track).tolist(), strict=True
            )
        ]
        self._pieces = sorted(pieces)
        self._found = [bytearray() for _ in self._tracks]
        self._next = 0
        self._position = 0

    def feed(self, block: bytes) -> None:
        """Take the next block; the first one starts at the start of the file."""
        begin, end = self._position, self._position + len(block)
        while self._next < len(self._pieces):
            offset, size, index = self._pieces[self._next]
            if offset >= end:
                break
            self._found[index] += block[max(offset - begin, 0) : offset + size - begin]
            if offset + size > end:
                break  # The rest is in the next block.
            self._next += 1
        self._position = end

    def _bytes(self, index: int) -> bytes:
        track = self._tracks[index]
        if len(self._found[index]) != int(track.sizes.sum(dtype=np.int64)):
            raise Mp4LayoutError(f"{self._chapter.source.name}: not read to the end")
        return bytes(self._found[index])

    def gps_times(self) -> GpsTimes:
        """Satellite time, stored about once a second, on the video's time axis."""
        local: list[float] = []
        utc: list[float] = []
        for index, track in enumerate(self._tracks):
            if track.sample_format != b"gpmd":
                continue
            data = self._bytes(index)
            deltas: NDArray[np.uint32] = np.repeat(
                track.time_to_sample[:, 1], track.time_to_sample[:, 0]
            )
            ticks = np.cumsum(np.concatenate([[0], deltas[:-1]]))
            stops = np.cumsum(track.sizes, dtype=np.int64)
            for tick, size, stop in zip(
                ticks.tolist(), track.sizes.tolist(), stops.tolist(), strict=True
            ):
                moment = _payload_time(data[stop - size : stop])
                if moment is not None:
                    local.append(tick / track.timescale)
                    utc.append(moment)
        return GpsTimes(np.array(local), np.array(utc))

    def sound_file(self) -> bytes | None:
        """The sound alone as a small MP4, or None without a sound track."""
        for index, track in enumerate(self._tracks):
            if track.handler != b"soun":
                continue
            data = self._bytes(index)
            sizes = _chunk_sizes(track)
            starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.uint64)
            sound = replace(
                self._chapter,
                media_offset=0,
                media_size=len(data),
                tracks=(replace(track, chunk_offsets=starts),),
            )
            header = _header(sound, len(data))
            return header + data + _index([sound], [len(header)])
        return None


__all__ = [
    "Chapter",
    "GpsTimes",
    "JoinedRecording",
    "LocalMedia",
    "MediaSource",
    "Mp4LayoutError",
    "SideTracks",
    "join_chapters",
    "read_chapter",
]
