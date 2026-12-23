"""Background chunk manager shared by chunked training backends.

This module owns the lifecycle of background-generated chunks. Task-specific
scene generation is injected via ``chunk_generator_factory`` so downstream
tasks can reuse the same buffering, readiness, and cleanup behavior.
"""

from __future__ import annotations

import logging
import shutil
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

logger = logging.getLogger(__name__)

# Every attempt draws new scenes, so one failure may concern only those scenes.
_MAX_ATTEMPTS = 3
_WAIT_NOTICE_SECONDS = 60.0


class ChunkGenerator(Protocol):
    """Callable that fills a chunk directory with scenes ``first_scene`` onwards."""

    def __call__(
        self,
        chunk_dir: Path,
        *,
        first_scene: int,
        num_scenes: int,
        stop_event: threading.Event,
    ) -> None: ...


class ChunkManager:
    """Generate numbered training chunks in the background, ahead of their use.

    Chunk ``n`` always holds the same scenes. A resumed run can therefore ask for
    the chunk that its epoch belongs to, without generating the ones before it.
    """

    def __init__(
        self,
        *,
        chunks_dir: str | Path,
        chunk_generator_factory: Callable[[], ChunkGenerator],
        scenes_per_chunk: int,
        prefetch_chunks: int,
    ) -> None:
        self.session_dir = Path(chunks_dir) / f"session_{uuid.uuid4().hex}"
        self.session_dir.mkdir(parents=True)

        self.chunk_generator_factory = chunk_generator_factory
        self.scenes_per_chunk = scenes_per_chunk
        self.prefetch_chunks = prefetch_chunks

        self._ready: dict[int, Path] = {}
        self._wanted = range(0)
        # Guards the two fields above and announces their changes.
        self._changed = threading.Condition()
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._generation_error: BaseException | None = None

    def use(self, number: int) -> Path:
        """Wait for chunk ``number`` and return its directory.

        Also starts generating the next ``prefetch_chunks`` chunks and deletes the
        chunks that are neither in use nor among those. Raises once generation has
        given up.
        """
        with self._changed:
            self._wanted = range(number, number + self.prefetch_chunks + 1)
            for other in [ready for ready in self._ready if ready not in self._wanted]:
                self._delete_in_background(self._ready.pop(other))
            if self._worker_thread is None:
                self._worker_thread = threading.Thread(
                    target=self._generation_loop, daemon=True, name="chunk-generator"
                )
                self._worker_thread.start()
            self._changed.notify_all()
            waited = 0.0
            while number not in self._ready:
                if self._stop_event.is_set():
                    raise RuntimeError(f"Chunk generation stopped before chunk {number}.")
                if self._generation_error is not None:
                    raise RuntimeError(
                        "No more training chunks will arrive: the chunk generator could "
                        f"not be built or failed {_MAX_ATTEMPTS} times for one chunk."
                    ) from self._generation_error
                if not self._changed.wait(_WAIT_NOTICE_SECONDS):
                    waited += _WAIT_NOTICE_SECONDS
                    logger.info("Training has waited %.0f s for chunk %d.", waited, number)
            return self._ready[number]

    def stop(self) -> None:
        """Stop the generation thread and delete every chunk of this session."""
        self._stop_event.set()
        with self._changed:
            self._changed.notify_all()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=30)
        if self.session_dir.exists():
            _delete(self.session_dir)
        logger.info("ChunkManager: background generation stopped.")

    def _generation_loop(self) -> None:
        try:
            chunk_generator = self.chunk_generator_factory()
            while (number := self._next_missing()) is not None:
                path = self._generate(chunk_generator, number)
                if path is None:
                    return
                with self._changed:
                    if number in self._wanted:
                        self._ready[number] = path
                        self._changed.notify_all()
                    else:
                        self._delete_in_background(path)
        except BaseException as error:
            # An error that stays in this thread would leave training waiting forever.
            with self._changed:
                self._generation_error = error
                self._changed.notify_all()

    def _next_missing(self) -> int | None:
        """Wait until a wanted chunk is missing; ``None`` once the manager stops."""
        with self._changed:
            while not self._stop_event.is_set():
                for number in self._wanted:
                    if number not in self._ready:
                        return number
                self._changed.wait()
        return None

    def _generate(self, chunk_generator: ChunkGenerator, number: int) -> Path | None:
        """Return the directory of the finished chunk; ``None`` once the manager stops."""
        for attempt in range(_MAX_ATTEMPTS):
            path = self.session_dir / f"chunk_{number}_{attempt}"
            path.mkdir()
            logger.info("ChunkManager: generating chunk %d (%d scenes) -> %s", number, self.scenes_per_chunk, path)
            try:
                chunk_generator(
                    path,
                    # Each attempt has its own scenes, so a failure moves no other chunk.
                    first_scene=(number * _MAX_ATTEMPTS + attempt) * self.scenes_per_chunk,
                    num_scenes=self.scenes_per_chunk,
                    stop_event=self._stop_event,
                )
                if self._stop_event.is_set():
                    return None
                _write_train_split(path)
            except Exception:
                logger.exception("ChunkManager: failed to generate chunk %d", number)
                _delete(path)
                if attempt == _MAX_ATTEMPTS - 1:
                    raise
            else:
                logger.info("ChunkManager: chunk %d ready.", number)
                return path
        raise AssertionError("unreachable")

    def _delete_in_background(self, path: Path) -> None:
        threading.Thread(target=_delete, args=(path,), daemon=True, name=f"delete-{path.name}").start()


def _write_train_split(chunk_dir: Path) -> None:
    scenes_dir = chunk_dir / "scenes"
    scenes = sorted(path.name for path in scenes_dir.glob("*") if path.is_dir())
    if not scenes:
        raise RuntimeError(f"No scenes were generated in {scenes_dir}")
    (chunk_dir / "train.txt").write_text("\n".join(scenes) + "\n", encoding="utf-8")


def _delete(path: Path) -> None:
    """Delete generated scenes; training can go on when the disk refuses."""
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        return
    except OSError:
        logger.exception("ChunkManager: error deleting %s", path)
