"""Recordings are read once, in the background, and reused by later sessions."""

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from src.tennis_scene.configuration.human_annotation import AudioSyncRuntimeConfig
from src.tennis_scene.human_annotation.web import audio
from src.tennis_scene.human_annotation.web.audio import AudioLibrary, AudioSource
from src.utils.video.writer import save_video_rgb
from tests.support.tennis_scene.human_annotation.audio_sync_inputs import (
    SAMPLE_RATE,
    record_hits,
)
from tests.support.time_limit import time_limit

SETTINGS = AudioSyncRuntimeConfig(SAMPLE_RATE, 100.0, None)


@pytest.fixture
def recordings(
    tmp_path: Path, rng: np.random.Generator, wav_writer: Callable[..., None]
) -> list[AudioSource]:
    sources = []
    for index, start_sec in enumerate((0.0, 2.0)):
        path = tmp_path / f"cam{index}.wav"
        samples = record_hits(rng, start_sec=start_sec, duration_sec=12.0)
        wav_writer(path, samples, SAMPLE_RATE)
        sources.append(AudioSource(f"cam{index}", path, 12.0))
    return sources


@contextmanager
def opened(sources: list[AudioSource], cache_dir: Path) -> Iterator[AudioLibrary]:
    library = AudioLibrary(sources, SETTINGS, cache_dir)
    library.start()
    try:
        yield library
    finally:
        library.close()


def read_all(library: AudioLibrary) -> list[audio.SoundTrack | None]:
    with time_limit(30):
        tracks = library.wait(threading.Event(), lambda camera, fraction: None)
    assert tracks is not None
    return tracks


def test_every_recording_is_drawn_and_ready_for_comparison(
    recordings: list[AudioSource], tmp_path: Path
) -> None:
    with opened(recordings, tmp_path / "cache") as library:
        first, second = read_all(library)
        state = library.snapshot()
        drawings = [library.drawing(camera) for camera in range(2)]
    assert [camera["status"] for camera in state["cameras"]] == ["ready", "ready"]
    assert [camera["progress"] for camera in state["cameras"]] == [1.0, 1.0]
    assert first is not None and second is not None
    # The hit at 4.3 s is the loudest moment around it, in each camera's own time.
    for drawing, hit in zip(drawings, (4.3, 2.3), strict=True):
        assert drawing is not None and len(drawing) == 1200
        steps = np.frombuffer(drawing, dtype=np.uint8)
        around = steps[round(hit * 100) - 50 : round(hit * 100) + 50]
        assert np.argmax(around) == pytest.approx(50, abs=1)
        assert around.max() * state["db_per_step"] > 20
    assert np.max(first.rise_db) == pytest.approx(
        max(drawings[0] or b"") * state["db_per_step"], abs=0.1
    )


def test_a_later_session_does_not_read_unchanged_recordings_again(
    recordings: list[AudioSource],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rng: np.random.Generator,
    wav_writer: Callable[..., None],
) -> None:
    cache = tmp_path / "cache"
    with opened(recordings, cache) as library:
        before = read_all(library)
    decoded = []
    original = audio.read_audio_mono

    def record(path: Path, **options: object) -> np.ndarray:
        decoded.append(path.name)
        result: np.ndarray = original(path, **options)
        return result

    monkeypatch.setattr(audio, "read_audio_mono", record)
    with opened(recordings, cache) as library:
        again = read_all(library)
    assert decoded == []
    for old, new in zip(before, again, strict=True):
        assert old is not None and new is not None
        np.testing.assert_array_equal(old.rise_db, new.rise_db)

    # A replaced recording and a damaged cache file are read again.
    wav_writer(
        recordings[0].path,
        record_hits(rng, start_sec=1.0, duration_sec=9.0),
        SAMPLE_RATE,
    )
    (cache / "cam1.npz").write_bytes(b"cut off")
    with opened(recordings, cache) as library:
        replaced = read_all(library)
    assert decoded == ["cam0.wav", "cam1.wav"]
    assert replaced[0] is not None and replaced[0].rise_db.size == 900
    decoded.clear()
    with opened(recordings, cache) as library:
        read_all(library)
    assert decoded == []


def test_a_recording_without_sound_does_not_hold_up_the_others(
    recordings: list[AudioSource], tmp_path: Path
) -> None:
    silent = tmp_path / "silent.mp4"
    save_video_rgb(np.zeros((4, 32, 48, 3), dtype=np.uint8), silent, fps=10.0)
    sources = [AudioSource("silent", silent, 0.4), recordings[0]]
    with opened(sources, tmp_path / "cache") as library:
        tracks = read_all(library)
        state = library.snapshot()["cameras"]
        assert library.drawing(0) is None
    assert tracks[0] is None and tracks[1] is not None
    assert [camera["status"] for camera in state] == ["failed", "ready"]
    assert "No audio stream" in state[0]["message"]


def test_sound_stays_usable_when_it_cannot_be_kept(
    recordings: list[AudioSource], tmp_path: Path
) -> None:
    (tmp_path / "file").write_text("not a directory")
    with opened(recordings, tmp_path / "file" / "cache") as library:
        assert all(track is not None for track in read_all(library))


def test_closing_stops_the_reading_and_keeps_nothing_unfinished(
    recordings: list[AudioSource], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, released = threading.Event(), threading.Event()

    def endless(path: Path, *, on_progress: Callable[[float], None], **_: object) -> None:
        on_progress(3.0)
        entered.set()
        assert released.wait(10)
        on_progress(4.0)  # raises once the library is closing
        pytest.fail("the reading went on after closing")

    monkeypatch.setattr(audio, "read_audio_mono", endless)
    library = AudioLibrary(recordings, SETTINGS, tmp_path / "cache")
    library.start()
    with time_limit(20):
        assert entered.wait(10)
        assert library.snapshot()["cameras"][0] == {
            "camera_id": "cam0", "status": "reading", "progress": 0.25, "message": "",
        }
        closing = threading.Thread(target=library.close)
        closing.start()
        # A synchronization that waits for the sound gives up as well.
        assert library.wait(threading.Event(), lambda camera, fraction: None) is None
        released.set()
        closing.join()
    assert library.snapshot()["cameras"][0]["status"] == "reading"
    assert not (tmp_path / "cache").exists()
