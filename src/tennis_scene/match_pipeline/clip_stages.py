"""Run the CPU work of the clips side by side."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import replace
from functools import partial
from threading import Event
from typing import TYPE_CHECKING, Any, TypeVar, cast

from src.tennis_scene.pipeline.runtime.cpu_workers import (
    CpuPool,
    finish_interrupt_cleanup,
)
from src.utils.checksum import dual_sha256, files_read_once

from .deadline import announce_stage

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from .progress import MatchProgress, StageResult

ResultT = TypeVar("ResultT")


def _in_worker(function: Callable[..., ResultT], *inputs: Any) -> ResultT:
    """The steps of one stage check the same files of the clip again and again."""
    with files_read_once():
        return function(*inputs)


def _with_digests(action: Callable[..., StageResult], *inputs: Any) -> StageResult:
    """Hash the outputs here, because the parent can hash only one clip at a time."""
    result = action(*inputs)
    return replace(result, digests={path: dual_sha256(path) for path in result.files})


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
        """Record the stage for every clip and return the recorded details."""

        def record(clip: str) -> dict[str, Any]:
            work = partial(
                self._call, clip, stage, partial(_with_digests, action), inputs[clip]
            )
            details: dict[str, Any] = self._progress.run(f"{stage}/{clip}", work)
            return details

        return self._each(stage, inputs, record)

    def map(
        self,
        stage: str,
        function: Callable[..., ResultT],
        inputs: Mapping[str, tuple[Any, ...]],
    ) -> dict[str, ResultT]:
        """Return a value for every clip to a stage that is recorded as a whole."""
        return self._each(
            stage, inputs, lambda clip: self._call(clip, stage, function, inputs[clip])
        )

    def _call(
        self,
        clip: str,
        stage: str,
        function: Callable[..., ResultT],
        inputs: tuple[Any, ...],
    ) -> ResultT:
        work = partial(_in_worker, function)
        result: ResultT = self._pool.call((clip, stage), work, *inputs)
        return result

    def _each(
        self, stage: str, clips: Iterable[str], work: Callable[[str], ResultT]
    ) -> dict[str, ResultT]:
        """Work on every clip.

        After a failure no further clip starts. Clips that already run finish,
        so that the next attempt can reuse them.
        """
        failed = Event()

        def one(clip: str) -> ResultT | None:
            if failed.is_set():
                return None
            name = f"{stage}/{clip}"
            announce_stage(name)
            try:
                return work(clip)
            except BaseException:
                failed.set()
                raise
            finally:
                announce_stage(name, timeout_factor=None)

        # Each clip has its own deadline while this thread waits for all of them.
        announce_stage(stage, timeout_factor=None)
        running = {clip: self._threads.submit(one, clip) for clip in clips}
        wait(running.values())
        announce_stage(stage)
        # A clip that did not start has no result, but then another one raises here.
        return {
            clip: cast(ResultT, future.result()) for clip, future in running.items()
        }
