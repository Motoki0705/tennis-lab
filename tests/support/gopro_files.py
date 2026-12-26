"""Tiny files with the box layout of a HERO5 chapter; the media data is filler."""

from __future__ import annotations

import struct
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

VIDEO_SCALE = 60_000
SAMPLES_PER_CHUNK = 2


def box(kind: bytes, *payload: bytes) -> bytes:
    body = b"".join(payload)
    return struct.pack(">I4s", 8 + len(body), kind) + body


def _table(kind: bytes, columns: int, values: Sequence[int]) -> bytes:
    return box(
        kind, struct.pack(f">II{len(values)}I", 0, len(values) // columns, *values)
    )


def gps_payload(utc: datetime | None) -> bytes:
    """One telemetry payload; ``None`` means that there was no position fix."""

    def entry(key: bytes, kind: bytes, data: bytes) -> bytes:
        padded = data + bytes(-len(data) % 4)
        return key + kind + struct.pack(">BH", len(data), 1) + padded

    moment = utc or datetime(2015, 1, 1, tzinfo=UTC)
    text = f"{moment:%y%m%d%H%M%S}.{moment.microsecond // 1000:03d}".encode()
    stream = entry(b"GPSF", b"L", struct.pack(">I", 3 if utc else 0)) + entry(
        b"GPSU", b"U", text
    )
    inner = b"STRM\0" + struct.pack(">BH", 1, len(stream)) + stream
    return b"DEVC\0" + struct.pack(">BH", 1, len(inner)) + inner


def _track(
    handler: bytes,
    sample_format: bytes,
    scale: int,
    delta: int,
    samples: Sequence[bytes],
    first_chunk: int,
    *,
    per_chunk: int,
    video: bool = False,
    excess: int = 0,
) -> bytes:
    duration = delta * len(samples) + excess
    chunks = []
    position = first_chunk
    for start in range(0, len(samples), per_chunk):
        chunks.append(position)
        position += sum(len(sample) for sample in samples[start : start + per_chunk])
    tables = [
        box(b"stsd", struct.pack(">II", 0, 1), box(sample_format, bytes(8))),
        _table(
            b"stts",
            2,
            [len(samples) - 1, delta, 1, delta + excess]
            if excess
            else [len(samples), delta],
        ),
        _table(b"stsc", 3, [1, per_chunk, 1]),
        box(
            b"stsz",
            struct.pack(f">III{len(samples)}I", 0, 0, len(samples), *map(len, samples)),
        ),
        _table(b"stco", 1, chunks),
    ]
    if video:
        tables += [
            _table(b"ctts", 2, [len(samples), 0]),
            _table(b"stss", 1, [1]),
        ]
    presented = duration * VIDEO_SCALE // scale
    return box(
        b"trak",
        box(
            b"tkhd",
            struct.pack(">5I", 0, 0, 0, 1, 0),
            struct.pack(">I", presented),
            bytes(60),
        ),
        box(b"edts", box(b"elst", struct.pack(">IIIII", 0, 1, presented, 0, 0x10000))),
        box(
            b"mdia",
            box(b"mdhd", struct.pack(">6I", 0, 0, 0, scale, duration, 0)),
            box(b"hdlr", bytes(8), handler, bytes(12)),
            box(b"minf", box(b"stbl", *tables)),
        ),
    )


def chapter_bytes(
    *,
    camera: bytes = b"\x01\x02",
    created: datetime,
    seconds: int = 4,
    seed: int = 1,
    gps_start: datetime | None = None,
    audio_format: bytes = b"mp4a",
    gps_excess_ms: int = 0,
) -> bytes:
    """A complete file: 10 video samples and one GPS payload for each second."""
    video = [
        bytes([seed, index % 251]) * (3 + index % 5) for index in range(seconds * 10)
    ]
    audio = [bytes([seed ^ 0x80, index % 251]) * 4 for index in range(seconds * 5)]
    gps = [
        gps_payload(
            None
            if gps_start is None
            else datetime.fromtimestamp(gps_start.timestamp() + second, UTC)
        )
        for second in range(seconds)
    ]
    repair = [bytes([seed]) * 7]
    ftyp = box(b"ftyp", b"mp41", bytes(8))
    media = [b"".join(samples) for samples in (video, audio, gps, repair)]
    starts = [len(ftyp) + 8]
    for block in media:
        starts.append(starts[-1] + len(block))
    stamp = int((created - datetime(1904, 1, 1, tzinfo=UTC)).total_seconds())
    moov = box(
        b"moov",
        box(
            b"mvhd",
            struct.pack(
                ">5I",
                0,
                stamp,
                stamp,
                VIDEO_SCALE,
                seconds * VIDEO_SCALE + VIDEO_SCALE // 100,
            ),
            bytes(80),
        ),
        box(b"udta", box(b"FIRM", b"HD5"), box(b"CAME", camera)),
        _track(
            b"vide",
            b"avc1",
            VIDEO_SCALE,
            6000,
            video,
            starts[0],
            per_chunk=SAMPLES_PER_CHUNK,
            video=True,
        ),
        _track(b"soun", audio_format, 48_000, 9600, audio, starts[1], per_chunk=5),
        _track(
            b"meta",
            b"gpmd",
            1000,
            1000,
            gps,
            starts[2],
            per_chunk=1,
            excess=gps_excess_ms,
        ),
        _track(b"meta", b"fdsc", 1000, 1000, repair, starts[3], per_chunk=1),
    )
    return ftyp + box(b"mdat", *media) + moov


def write_chapter(path: Path, **options: object) -> Path:
    path.write_bytes(chapter_bytes(**options))  # type: ignore[arg-type]
    return path
