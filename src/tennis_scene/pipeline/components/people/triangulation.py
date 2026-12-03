"""Player skeleton triangulation component."""

from __future__ import annotations

import multiprocessing
import os
from contextlib import nullcontext
from dataclasses import dataclass
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.pipeline.components.court.camera_alignment import (
    CameraAlignmentOutput,
)
from src.tennis_scene.pipeline.components.people.identity import IDENTITIES_PORT
from src.tennis_scene.pipeline.components.people.triangulation_worker import (
    solve_triangulation_window,
    triangulation_worker,
)
from src.tennis_scene.pipeline.contracts import ClipSource, ComponentIO, InputPort
from src.tennis_scene.pipeline.observation_types import GroupedObservations
from src.tennis_scene.pipeline.runtime.batching import (
    MAX_TRIANGULATION_WORKERS,
    TRIANGULATION_WORKER_RESERVE_BYTES,
    SourceMemory,
)
from src.tennis_scene.pipeline.runtime.cpu_processes import (
    cpu_spawn_environment,
    finish_interrupt_cleanup,
)
from src.tennis_scene.pipeline.runtime.cpu_workers import CpuWorkerComponent
from src.utils.geometry.triangulation import (
    PinholeCamera,
    PointTriangulationConfig,
    TriangulatedPoints,
)
from src.utils.inference_recording import merge_worker_events, worker_recording_context

_MAX_WINDOW_FRAMES = 256
_TARGET_WINDOW_INPUT_BYTES = 4 * 1024**2


@dataclass(frozen=True)
class PlayerTriangulationInput:
    source: ClipSource
    alignment: CameraAlignmentOutput
    observations: GroupedObservations


@dataclass(frozen=True)
class PlayerSkeleton:
    positions: NDArray[np.float32]  # (P,T,17,3)
    valid: NDArray[np.bool_]
    reasons: NDArray[np.uint8]
    inliers: NDArray[np.bool_]  # (P,V,T,17)
    reprojection_px: NDArray[np.float32]

    def write_window(self, start: int, stop: int, results: tuple[TriangulatedPoints, ...]) -> None:
        for player, result in enumerate(results):
            self.positions[player, start:stop] = result.positions
            self.valid[player, start:stop] = result.valid
            self.reasons[player, start:stop] = result.reasons
            self.inliers[player, :, start:stop] = result.inliers
            self.reprojection_px[player, :, start:stop] = result.reprojection_px


@dataclass(frozen=True)
class PlayerTriangulationOutput:
    skeleton: PlayerSkeleton | None


class PlayerTriangulationModule(CpuWorkerComponent[PlayerTriangulationInput, PlayerTriangulationOutput]):
    def __init__(
        self,
        camera_ids: tuple[str, ...],
        *,
        reprojection_px: float,
        joint_confidence: float,
        enabled: bool = True,
    ) -> None:
        self.reprojection_px = reprojection_px
        self.joint_confidence = joint_confidence
        self.enabled = enabled
        self.io = ComponentIO(
            "player_triangulation",
            PlayerTriangulationInput,
            PlayerTriangulationOutput,
            {
                "alignment": InputPort("aligned_cameras"),
                "calibration": InputPort("local_court_calibration"),
                "identities": IDENTITIES_PORT,
                **{f"pose_{camera}": InputPort("person_poses", 2) for camera in camera_ids},
            },
            "player_skeletons",
        )

    def process(
        self, inputs: PlayerTriangulationInput, *, workers: int = 1, memory: SourceMemory | None = None,
        staging: Path | None = None,
    ) -> PlayerTriangulationOutput:
        geometry = inputs.alignment.geometry
        if geometry is None or not self.enabled:
            return PlayerTriangulationOutput(None)
        scale = inputs.source.pixel_threshold_scale
        return PlayerTriangulationOutput(
            triangulate_players(
                inputs.observations,
                geometry.cameras,
                reprojection_px=self.reprojection_px * scale,
                joint_confidence=self.joint_confidence,
                workers=workers, memory=memory, staging=staging,
            )
        )


def triangulate_players(
    grouped: GroupedObservations,
    cameras: tuple[PinholeCamera, ...],
    *,
    reprojection_px: float,
    joint_confidence: float = 0.3,
    workers: int = 1,
    memory: SourceMemory | None = None,
    staging: Path | None = None,
) -> PlayerSkeleton:
    players, views, frames, joints, _ = grouped.uv_px.shape
    if joints != 17:
        raise ValueError("Player triangulation requires COCO17")
    if type(workers) is not int or not 1 <= workers <= MAX_TRIANGULATION_WORKERS:
        raise ValueError(f"Triangulation workers must be an integer in [1, {MAX_TRIANGULATION_WORKERS}]")
    if players and (grouped.visibility.shape != grouped.uv_px.shape[:-1] or
                    grouped.confidence.shape != grouped.visibility.shape):
        raise ValueError("Player UV, visibility and confidence axes must match")
    if players and (views != len(cameras) or views < 2 or len({camera.camera_id for camera in cameras}) != views):
        raise ValueError("Distinct cameras must match observations")
    workers = min(workers, max(1, frames))
    input_bytes = grouped.uv_px.nbytes + grouped.visibility.nbytes + grouped.confidence.nbytes
    points = players * frames * joints
    # Include grouped inputs, float64 solver conversions, boolean indexing and
    # the result plus in-flight serialized copies in both directions.
    working_bytes = 3 * input_bytes + points * (64 * views + 3 * (14 + 5 * views))
    working_bytes += grouped.identities.nbytes + grouped.raw_indices.nbytes
    if players and workers > 1:
        working_bytes += workers * TRIANGULATION_WORKER_RESERVE_BYTES
    workspace = nullcontext() if memory is None else memory.workspace(working_bytes)
    with workspace:
        output = PlayerSkeleton(
            np.empty((players, frames, joints, 3), np.float32),
            np.empty((players, frames, joints), bool),
            np.empty((players, frames, joints), np.uint8),
            np.empty((players, views, frames, joints), bool),
            np.empty((players, views, frames, joints), np.float32),
        )
        if players:
            config = PointTriangulationConfig(reprojection_px, (-0.5, 4.0))
            if workers == 1:
                output.write_window(0, frames, solve_triangulation_window(
                    grouped.uv_px, grouped.confidence, grouped.visibility, cameras, config, joint_confidence,
                ))
            else:
                window = min(_MAX_WINDOW_FRAMES, (frames + workers - 1) // workers,
                             max(1, _TARGET_WINDOW_INPUT_BYTES // (input_bytes // frames)))
                _triangulate_windows(grouped, cameras, config, joint_confidence, workers, window, output, staging)
    return output


def _triangulate_windows(
    grouped: GroupedObservations, cameras: tuple[PinholeCamera, ...], config: PointTriangulationConfig,
    joint_confidence: float, workers: int, window: int, output: PlayerSkeleton, staging: Path | None,
) -> None:
    frames = grouped.uv_px.shape[2]
    starts = iter(range(0, frames, window))
    recording = worker_recording_context()
    events = nullcontext(None) if recording is None else TemporaryDirectory(prefix=".triangulation-", dir=staging)
    with events as directory:
        context = multiprocessing.get_context("spawn")
        processes: dict[Connection, BaseProcess] = {}
        pending: dict[Connection, tuple[int, int, Path | None]] = {}

        def submit(connection: Connection) -> None:
            start = next(starts, None)
            if start is None:
                return
            stop = min(start + window, frames)
            path = None if directory is None else Path(directory) / f"{start}.jsonl"
            connection.send((grouped.uv_px[:, :, start:stop], grouped.confidence[:, :, start:stop],
                             grouped.visibility[:, :, start:stop], start, path))
            pending[connection] = (start, stop, path)

        completed = False
        try:
            with cpu_spawn_environment(1):
                for _ in range(workers):
                    parent, child = context.Pipe()
                    try:
                        with child:
                            process: BaseProcess = context.Process(target=triangulation_worker,
                                args=(child, os.getpid(), cameras, config, joint_confidence, recording))
                            process.start()
                            processes[parent] = process
                    except BaseException:
                        parent.close()
                        raise
            for connection in processes:
                submit(connection)
            while pending:
                for connection in cast(list[Connection], wait(pending)):
                    start, stop, path = pending.pop(connection)
                    try:
                        result, count = connection.recv()
                    except (EOFError, ConnectionError) as error:
                        raise RuntimeError(f"Triangulation process terminated abruptly at frames [{start}, {stop})") from error
                    if path is not None:
                        merge_worker_events(recording, path, count)
                    if isinstance(result, Exception):
                        raise result
                    output.write_window(start, stop, result)
                    submit(connection)
            completed = True
        finally:
            with finish_interrupt_cleanup(terminate=True):
                for connection, process in processes.items():
                    if not completed and process.is_alive():
                        process.kill()
                    connection.close()
                for process in processes.values():
                    process.join()
                errors = [process.exitcode for process in processes.values() if process.exitcode != 0]
                for process in processes.values():
                    process.close()
                if completed and errors:
                    raise RuntimeError(f"Triangulation processes exited with status {errors}")
