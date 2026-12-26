"""Joining GoPro chapters must keep every sample and refuse what does not fit."""

import hashlib
import struct
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from src.utils.video.gopro import (
    LocalMedia,
    Mp4LayoutError,
    SideTracks,
    join_chapters,
    read_chapter,
)
from tests.support.gopro_files import SAMPLES_PER_CHUNK, write_chapter

START = datetime(2026, 12, 22, 10, 18, 34, tzinfo=UTC)


def chapters(tmp_path: Path, *lengths: int, **options):
    created = START
    found = []
    for index, seconds in enumerate(lengths):
        path = tmp_path / f"{index}.MP4"
        write_chapter(path, created=created, seconds=seconds, seed=index + 1, **options)
        found.append(read_chapter(LocalMedia(path)))
        created += timedelta(seconds=seconds)
    return found


def test_every_sample_is_found_at_its_new_position(tmp_path):
    """Chapters of different length: a mixed-up base or chunk number reads other bytes."""
    parts = chapters(tmp_path, 4, 7)
    target = tmp_path / "joined.mp4"
    joined = join_chapters(parts)
    md5 = joined.write(target, lambda count: None)

    data = target.read_bytes()
    assert len(data) == joined.size and hashlib.md5(data).hexdigest() == md5
    result = read_chapter(LocalMedia(target))
    video = result.track(b"vide")
    assert video.sizes.size == 110 and result.video_sec == 11 == joined.video_sec
    assert video.sync_samples is not None
    assert video.sync_samples.tolist() == [1, 41]
    # Two samples per chunk; the second chapter starts with sample 40, chunk 20.
    assert video.chunk_offsets.size == 110 // SAMPLES_PER_CHUNK
    assert video.sample_to_chunk.tolist() == [[1, 2, 1], [21, 2, 1]]
    for sample, seed, index in ((0, 1, 0), (38, 1, 38), (40, 2, 0), (108, 2, 68)):
        start = int(video.chunk_offsets[sample // SAMPLES_PER_CHUNK])
        expected = bytes([seed, index % 251]) * (3 + index % 5)
        assert int(video.sizes[sample]) == len(expected)
        assert data[start : start + len(expected)] == expected
    assert result.created == START and result.camera_mark == "0102"
    # GoPro's repair data points into the original file and is dropped.
    assert [t.sample_format for t in result.tracks] == [b"avc1", b"mp4a", b"gpmd"]


def side_tracks(path: Path, block: int) -> SideTracks:
    side = SideTracks(read_chapter(LocalMedia(path)))
    data = path.read_bytes()
    for start in range(0, len(data), block):
        side.feed(data[start : start + block])
    return side


@pytest.mark.parametrize("block", [1, 37, 1 << 20])
def test_gps_times_stay_on_the_video_over_the_chapters(tmp_path, block):
    """Real telemetry runs 8 ms longer than the pictures of its chapter."""
    utc = datetime(2026, 12, 22, 1, 18, 34, 250_000, tzinfo=UTC)
    parts = []
    for index, (start, seconds) in enumerate(((0, 4), (4, 3), (7, 2))):
        path = tmp_path / str(index)
        write_chapter(
            path,
            created=START + timedelta(seconds=start),
            seconds=seconds,
            gps_start=utc + timedelta(seconds=start),
            gps_excess_ms=8,
        )
        parts.append(read_chapter(LocalMedia(path)))
    join_chapters(parts).write(tmp_path / "joined", lambda count: None)
    times = side_tracks(tmp_path / "joined", block).gps_times()
    np.testing.assert_allclose(times.local_sec, np.arange(9), atol=1e-9)
    np.testing.assert_allclose(times.utc_sec, utc.timestamp() + np.arange(9))


def test_times_without_a_position_fix_are_ignored(tmp_path):
    chapters(tmp_path, 5)
    assert side_tracks(tmp_path / "0.MP4", 64).gps_times().local_sec.size == 0


def test_sound_alone_keeps_every_sample_and_its_time(tmp_path):
    join_chapters(chapters(tmp_path, 4, 3)).write(tmp_path / "joined", lambda c: None)
    sound = side_tracks(tmp_path / "joined", 101).sound_file()
    assert sound is not None
    (tmp_path / "sound").write_bytes(sound)
    chapter = read_chapter(LocalMedia(tmp_path / "sound"))
    (track,) = chapter.tracks
    whole = read_chapter(LocalMedia(tmp_path / "joined")).track(b"soun")
    assert track.time_to_sample.tolist() == whole.time_to_sample.tolist()
    expected = [
        bytes([seed ^ 0x80, i]) * 4 for seed, n in ((1, 20), (2, 15)) for i in range(n)
    ]
    assert sound[chapter.media_offset :][: chapter.media_size] == b"".join(expected)
    assert track.chunk_offsets.tolist() == [
        chapter.media_offset + 40 * i for i in range(7)
    ]


def test_side_tracks_need_the_whole_file(tmp_path):
    chapters(tmp_path, 4)
    side = SideTracks(read_chapter(LocalMedia(tmp_path / "0.MP4")))
    side.feed((tmp_path / "0.MP4").read_bytes()[:300])
    with pytest.raises(Mp4LayoutError, match="not read to the end"):
        side.sound_file()


@pytest.mark.parametrize("change", [{"camera": b"\x09"}, {"audio_format": b"lpcm"}])
def test_chapters_of_another_recording_are_refused(tmp_path, change):
    first = write_chapter(tmp_path / "a", created=START)
    second = write_chapter(tmp_path / "b", created=START, **change)
    parts = [read_chapter(LocalMedia(path)) for path in (first, second)]
    with pytest.raises(Mp4LayoutError, match="different settings"):
        join_chapters(parts)


def test_unfinished_and_cut_files_are_refused(tmp_path):
    data = write_chapter(tmp_path / "whole", created=START).read_bytes()
    index_at = data.index(b"moov") - 4
    (tmp_path / "unclosed").write_bytes(data[:index_at])
    with pytest.raises(Mp4LayoutError, match="not closed"):
        read_chapter(LocalMedia(tmp_path / "unclosed"))
    (tmp_path / "cut").write_bytes(data[:-20])
    with pytest.raises(Mp4LayoutError, match="cut off"):
        read_chapter(LocalMedia(tmp_path / "cut"))


def test_a_source_that_ends_early_never_becomes_a_short_video(tmp_path):
    part = chapters(tmp_path, 4)[0]
    path = tmp_path / "0.MP4"
    path.write_bytes(path.read_bytes()[:200])
    with pytest.raises(OSError, match="ended early"):
        join_chapters([part]).write(tmp_path / "joined", lambda count: None)


def test_positions_beyond_four_gigabytes_are_stored(tmp_path):
    """The joined file is about 12 GB, so positions need 64 bits."""
    parts = chapters(tmp_path, 4)
    index = join_chapters(parts).index
    assert b"co64" in index and b"stco" not in index
    header = join_chapters(parts).header
    assert struct.unpack(">I4sQ", header[-16:])[:2] == (1, b"mdat")
