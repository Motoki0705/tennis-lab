"""Every camera's sound, read once in the background and kept for later sessions."""

from __future__ import annotations

import json
import logging
import os
import threading
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.tennis_scene.configuration.human_annotation import AudioSyncRuntimeConfig
from src.tennis_scene.human_annotation.audio_sync import SoundTrack, build_sound_track
from src.utils.video import read_audio_mono

LOGGER = logging.getLogger(__name__)

# Raise this whenever build_sound_track changes, so that saved tracks are rebuilt.
TRACK_VERSION = 1
DB_PER_STEP = 0.2


class _Stopped(Exception):
    """The server is closing; the unfinished recording is read again next time."""


@dataclass(frozen=True, slots=True)
class AudioSource:
    camera_id: str
    path: Path
    duration_sec: float


@dataclass
class _Reading:
    source: AudioSource
    status: Literal["waiting", "reading", "ready", "failed"] = "waiting"
    progress: float = 0.0
    message: str = ""
    track: SoundTrack | None = field(default=None, repr=False)

    @property
    def finished(self) -> bool:
        return self.status in ("ready", "failed")


class AudioLibrary:
    """Reads one recording at a time: they usually share a single disk."""

    def __init__(
        self,
        sources: Sequence[AudioSource],
        settings: AudioSyncRuntimeConfig,
        cache_dir: Path,
    ) -> None:
        self.settings = settings
        self.cache_dir = cache_dir
        self._readings = [_Reading(source) for source in sources]
        self._changed = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._read_all, name="human-annotation-audio", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()

    def snapshot(self) -> dict[str, Any]:
        with self._changed:
            return {
                "rate": self.settings.envelope_rate,
                "db_per_step": DB_PER_STEP,
                "cameras": [
                    {
                        "camera_id": reading.source.camera_id,
                        "status": reading.status,
                        "progress": reading.progress,
                        "message": reading.message,
                    }
                    for reading in self._readings
                ],
            }

    def drawing(self, camera: int) -> bytes | None:
        """One byte per envelope sample: the rise above the background."""
        with self._changed:
            track = self._readings[camera].track
        if track is None:
            return None
        steps = np.clip(np.rint(track.rise_db / DB_PER_STEP), 0, 255)
        return bytes(steps.astype(np.uint8))

    def wait(
        self, cancel: threading.Event, on_progress: Callable[[str, float], None]
    ) -> list[SoundTrack | None] | None:
        """Wait for every recording; ``None`` once cancelled or closed.

        A recording without usable sound is ``None`` in the returned list.
        """
        with self._changed:
            while not all(reading.finished for reading in self._readings):
                if cancel.is_set() or self._stop.is_set():
                    return None
                current = next(r for r in self._readings if not r.finished)
                done = sum(r.progress for r in self._readings) / len(self._readings)
                on_progress(current.source.camera_id, done)
                self._changed.wait(timeout=0.2)
            return [reading.track for reading in self._readings]

    def _update(self, reading: _Reading, **values: Any) -> None:
        with self._changed:
            for name, value in values.items():
                setattr(reading, name, value)
            self._changed.notify_all()

    def _read_all(self) -> None:
        for reading in self._readings:
            source = reading.source
            self._update(reading, status="reading")
            try:
                track = self._load(source) or self._read(reading)
            except _Stopped:
                return
            except Exception as error:
                # Whatever went wrong, a waiting synchronization has to go on
                # with the other cameras and the page has to say so.
                LOGGER.warning("No sound from %s", source.path, exc_info=True)
                self._update(
                    reading, status="failed", progress=1.0, message=str(error)
                )
            else:
                self._update(reading, status="ready", progress=1.0, track=track)

    def _read(self, reading: _Reading) -> SoundTrack:
        source, settings = reading.source, self.settings

        def progress(seconds: float) -> None:
            if self._stop.is_set():
                raise _Stopped
            self._update(reading, progress=min(seconds / source.duration_sec, 1.0))

        track = build_sound_track(
            read_audio_mono(
                source.path,
                sample_rate=settings.sample_rate,
                max_seconds=settings.max_seconds,
                container_time=True,
                on_progress=progress,
            ),
            sample_rate=settings.sample_rate,
            envelope_rate=settings.envelope_rate,
        )
        try:
            self._save(source, track)
        except OSError as error:
            LOGGER.warning(
                "The sound of %s will be read again next time: %s",
                source.camera_id,
                error,
            )
        return track

    def _identity(self, source: AudioSource) -> str:
        stat = source.path.stat()
        return json.dumps(
            {
                "track_version": TRACK_VERSION,
                "path": str(source.path.resolve()),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "sample_rate": self.settings.sample_rate,
                "envelope_rate": self.settings.envelope_rate,
                "max_seconds": self.settings.max_seconds,
            },
            sort_keys=True,
        )

    def _file(self, source: AudioSource) -> Path:
        return self.cache_dir / f"{source.camera_id}.npz"

    def _load(self, source: AudioSource) -> SoundTrack | None:
        path = self._file(source)
        try:
            with np.load(path, allow_pickle=False) as saved:
                if str(saved["identity"]) != self._identity(source):
                    return None
                return SoundTrack(self.settings.envelope_rate, saved["rise_db"])
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
            LOGGER.warning("Rebuilding the unreadable sound cache %s: %s", path, error)
            return None

    def _save(self, source: AudioSource, track: SoundTrack) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._file(source)
        temporary = path.with_name(f".{path.stem}.{os.getpid()}.npz")
        try:
            np.savez(
                temporary, identity=self._identity(source), rise_db=track.rise_db
            )
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


__all__ = ["DB_PER_STEP", "AudioLibrary", "AudioSource"]
