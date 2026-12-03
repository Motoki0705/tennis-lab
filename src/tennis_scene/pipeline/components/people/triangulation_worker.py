"""Solve a frame interval without importing pipeline models in a spawned process."""

from __future__ import annotations

import ctypes
import os
import signal
import sys
import traceback
from contextlib import nullcontext
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.pipeline.runtime.cpu_processes import STARTUP_SIGNALS
from src.utils.geometry.triangulation import (
    PinholeCamera,
    PointTriangulationConfig,
    TriangulatedPoints,
    triangulate_points,
)
from src.utils.inference_recording import WorkerRecording, collect_worker_events, span


def _initialize_triangulation_worker(parent_pid: int) -> None:
    if sys.platform == "linux":
        # The coordinator normally joins us. Also stop if it is killed before it
        # can run cleanup, and close the race with its exit during spawn/import.
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, int(signal.SIGKILL), 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
            errno = ctypes.get_errno()
            raise OSError(errno, os.strerror(errno))
    if os.getppid() != parent_pid:
        os._exit(1)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, STARTUP_SIGNALS)
    torch = sys.modules.get("torch")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or (torch is not None and torch.cuda.is_initialized()):
        raise RuntimeError("CUDA was initialized or exposed in a triangulation worker")


def solve_triangulation_window(
    uv_px: NDArray[np.float32], confidence: NDArray[np.float32], visibility: NDArray[np.bool_],
    cameras: tuple[PinholeCamera, ...], config: PointTriangulationConfig, joint_confidence: float,
) -> tuple[TriangulatedPoints, ...]:
    return tuple(
        triangulate_points(uv, visible & (conf >= joint_confidence), cameras, config=config, confidence=conf)
        for uv, conf, visible in zip(uv_px, confidence, visibility, strict=True)
    )


def _run_triangulation_window(
    uv_px: NDArray[np.float32], confidence: NDArray[np.float32], visibility: NDArray[np.bool_],
    cameras: tuple[PinholeCamera, ...], config: PointTriangulationConfig, joint_confidence: float,
    start: int, recording: WorkerRecording | None, event_path: Path | None,
) -> tuple[tuple[TriangulatedPoints, ...] | Exception, int]:
    events = nullcontext(None) if event_path is None else collect_worker_events(recording, event_path)
    value: tuple[TriangulatedPoints, ...] | Exception
    with events as recorder:
        try:
            with span("postprocess", operation="triangulate_points", frame_start=start,
                      frame_stop=start + uv_px.shape[2], worker_pid=os.getpid()):
                value = solve_triangulation_window(uv_px, confidence, visibility, cameras, config, joint_confidence)
        except Exception as error:
            error.add_note(traceback.format_exc())
            value = error
    return value, 0 if recorder is None else recorder.event_count


def triangulation_worker(
    connection: Connection, parent_pid: int, cameras: tuple[PinholeCamera, ...],
    config: PointTriangulationConfig, joint_confidence: float, recording: WorkerRecording | None,
) -> None:
    with connection:
        _initialize_triangulation_worker(parent_pid)
        while True:
            try:
                uv_px, confidence, visibility, start, path = connection.recv()
            except EOFError:
                return
            connection.send(_run_triangulation_window(
                uv_px, confidence, visibility, cameras, config, joint_confidence, start, recording, path,
            ))
