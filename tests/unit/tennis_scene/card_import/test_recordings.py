"""A card can hold files of several cameras and matches; only true chapters join."""

from datetime import UTC, datetime, timedelta

import src.tennis_scene.card_import.recordings as recordings_module
from src.tennis_scene.card_import.recordings import find_recordings, same_match
from src.utils.video.gopro import LocalMedia
from tests.support.gopro_files import write_chapter

START = datetime(2026, 12, 22, 10, 18, 34, tzinfo=UTC)


def card(tmp_path, *files):
    """Each file: name, camera, start in seconds after START, length."""
    sources = []
    for name, camera, start, seconds in files:
        write_chapter(
            tmp_path / name,
            camera=camera,
            created=START + timedelta(seconds=start),
            seconds=seconds,
        )
        sources.append(LocalMedia(tmp_path / name))
    return find_recordings(sources)


def names(recording):
    return [chapter.source.name for chapter in recording.chapters]


def test_chapters_are_joined_in_order_and_newest_recording_is_first(tmp_path):
    found = card(
        tmp_path,
        ("GP020007.MP4", b"a", 40, 5),
        ("GOPR0007.MP4", b"a", 0, 20),
        ("GOPR0008.MP4", b"a", 90, 6),
        ("GP010007.MP4", b"a", 20, 20),
        ("notes.MP4", b"a", 0, 4),
    )
    assert [names(r) for r in found.recordings] == [
        ["GOPR0008.MP4"],
        ["GOPR0007.MP4", "GP010007.MP4", "GP020007.MP4"],
    ]
    assert round(found.recordings[1].duration_sec) == 45
    assert found.recordings[1].started == datetime(2026, 12, 22, 10, 18, 34)
    assert found.problems == ()


def test_leftover_chapters_of_another_recording_are_not_appended(tmp_path):
    """2026-12-24: camera 4 replaced GOPR4827 and left GP014827 of camera 3."""
    found = card(
        tmp_path,
        ("GOPR4827.MP4", b"four", 5000, 8),
        ("GP014827.MP4", b"three", 20, 20),
        ("GOPR0009.MP4", b"four", 0, 20),
        ("GP010009.MP4", b"four", 900, 20),  # Same camera, another recording.
    )
    assert [names(r) for r in found.recordings] == [["GOPR4827.MP4"], ["GOPR0009.MP4"]]
    assert len(found.problems) == 2 and "GP014827" in " ".join(found.problems)


def test_another_cameras_chapter_is_refused_even_when_the_times_fit(tmp_path):
    """Cameras of one match start together, so the times alone can agree."""
    found = card(
        tmp_path,
        ("GOPR4827.MP4", b"four", 0, 20),
        ("GP014827.MP4", b"three", 20, 20),
    )
    assert [names(r) for r in found.recordings] == [["GOPR4827.MP4"]]
    assert "GP014827" in found.problems[0]


def test_missing_middle_chapter_ends_the_recording(tmp_path):
    found = card(
        tmp_path,
        ("GOPR0007.MP4", b"a", 0, 20),
        ("GP020007.MP4", b"a", 40, 5),
    )
    assert names(found.recordings[0]) == ["GOPR0007.MP4"]
    assert "GP020007" in found.problems[0]


def test_a_full_last_chapter_is_reported_as_continued(tmp_path, monkeypatch):
    files = (("GOPR0007.MP4", b"a", 0, 20), ("GP010007.MP4", b"a", 20, 5))
    size = card(tmp_path, files[0]).recordings[0].size
    monkeypatch.setattr(recordings_module, "_FULL_CHAPTER_BYTES", size)
    assert card(tmp_path, files[0]).recordings[0].continued
    assert not card(tmp_path, *files).recordings[0].continued


def test_unreadable_file_is_named_and_the_rest_is_used(tmp_path):
    (tmp_path / "GOPR0001.MP4").write_bytes(b"\0\0\0\x08free")
    write_chapter(tmp_path / "GOPR0002.MP4", created=START)
    found = find_recordings(LocalMedia(p) for p in sorted(tmp_path.iterdir()))
    assert [r.number for r in found.recordings] == [2]
    assert "GOPR0001" in found.problems[0]


def test_same_match_needs_half_of_the_shorter_recording(tmp_path):
    found = card(
        tmp_path,
        ("GOPR0001.MP4", b"a", 0, 100),
        ("GOPR0002.MP4", b"a", 110, 100),
    ).recordings
    naive = START.replace(tzinfo=None)

    def numbers(start, seconds):
        return [
            r.number
            for r in same_match(found, naive + timedelta(seconds=start), seconds)
        ]

    assert numbers(-20, 90) == [1]
    assert numbers(105, 100) == [2]
    assert numbers(60, 100) == [2]  # 40 s with the first one, 50 s with the second.
    assert numbers(400, 100) == []
