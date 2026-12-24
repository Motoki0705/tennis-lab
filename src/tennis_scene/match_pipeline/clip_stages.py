"""Run the CPU stages of the clips side by side. Each clip keeps its own record."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from functools import partial
from threading import Event
from typing import TYPE_CHECKING, Any

from src.tennis_scene.pipeline.runtime.cpu_workers import (
    CpuPool,
    finish_interrupt_cleanup,
)

from .deadline import announce_stage

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from .progress import MatchProgress, StageResult


class ClipStages:
    """Worker processes for stages that read and write the files of one clip.

    One stage runs at a time, so a stage can rely on the previous one for every
    clip. Within a stage no clip sees another, and their order changes no output.
    """

    def __init__(self, progress: MatchProgress, workers: int) -> None:
        self._progress = progress
        self._pool = CpuPool(workers, threads=1)
        # Each thread waits for one worker and holds that clip's record and deadline.
        self._threads = ThreadPoolExecutor(workers, thread_name_prefix="clip-stage")

    def __enter__(self) -> ClipStages:
        self._pool.start_server()
        return self

    def __exit__(self, kind: type[BaseException] | None, *_: object) -> None:
        with finish_interrupt_cleanup():
            self._threads.shutdown(wait=False, cancel_futures=True)
            self._pool.close(abort=kind is not None)
            self._threads.shutdown()

    def run(
        self,
        stage: str,
        action: Callable[..., StageResult],
        inputs: Mapping[str, tuple[Any, ...]],
    ) -> dict[str, dict[str, Any]]:
        """Return each clip's recorded details.

        After a failure no further clip starts. Clips that already run finish,
        so that the next attempt can reuse them.
        """
        failed = Event()

        def record(clip: str) -> dict[str, Any]:
            if failed.is_set():
                return {}
            name = f"{stage}/{clip}"
            work = partial(self._pool.call, (clip, stage), action, *inputs[clip])
            try:
                details: dict[str, Any] = self._progress.run(name, work)
                return details
            except BaseException:
                failed.set()
                raise
            finally:
                announce_stage(name, timeout_factor=None)

        # Each clip has its own deadline while this thread waits for all of them.
        announce_stage(stage, timeout_factor=None)
        clips = {clip: self._threads.submit(record, clip) for clip in inputs}
        wait(clips.values())
        announce_stage(stage)
        return {clip: future.result() for clip, future in clips.items()}
