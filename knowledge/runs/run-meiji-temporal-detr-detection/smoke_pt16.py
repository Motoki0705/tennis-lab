"""Qualify PT16 on all 369 display frames of the pinned 003/cam0 series."""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from media_plan import open_series
from protocol import EVALUATION_SHA256, TEMPORAL_POLICY
from qualification_metrics import sampled_device_peak
from run_sequence import configure_threads, execution, run_series, score_condition
from score_baselines import _frame_context
from sequence_contract import SequentialDetector, SeriesKey, StepOutput
from sequence_outputs import read_condition, write_condition
from temporal_conditions import CONDITIONS, open_detector

from src.tennis_scene.evaluation.player_pose.bundle import load_reference_frames
from src.tennis_scene.evaluation.player_pose.temporal_detection import prepare_reference
from src.utils.checksum import dual_sha256
from src.utils.inference_benchmark import _cuda_measurements
from src.utils.io import write_json_atomic

SERIES = SeriesKey("video_000/clip_003", "cam0")
STANDARD = {
    "taq-motr-mix": "taq-pt16-stride1",
    "memotr": "memotr-pt16-stride1",
}


class TimedDetector:
    """Measure synchronized step wall time inside the real series runner."""

    def __init__(
        self,
        detector: SequentialDetector,
        synchronize: Callable[[], None],
        *,
        clock: Callable[[], float] = perf_counter,
    ) -> None:
        self.detector = detector
        self.model_id = detector.model_id
        self.backend = detector.backend
        self.lookahead_frames = detector.lookahead_frames
        self.synchronize = synchronize
        self.clock = clock
        self.reset_ms = 0.0
        self.step_ms: list[float] = []

    def reset(self, series: SeriesKey) -> None:
        self.synchronize()
        started = self.clock()
        self.detector.reset(series)
        self.synchronize()
        self.reset_ms = (self.clock() - started) * 1000
        self.step_ms.clear()

    def step(self, frame_bgr: np.ndarray, source_frame: int) -> list[StepOutput]:
        started = self.clock()
        outputs = self.detector.step(frame_bgr, source_frame)
        self.synchronize()
        self.step_ms.append((self.clock() - started) * 1000)
        return outputs

    def flush(self) -> list[StepOutput]:
        outputs = self.detector.flush()
        self.synchronize()
        return outputs

    def describe(self) -> dict[str, Any]:
        return self.detector.describe()


def qualify(args: argparse.Namespace) -> dict[str, Any]:
    series = next(
        item
        for item in open_series(args.cohort, args.source)
        if (item.clip_id, item.camera_id) == (SERIES.clip_id, SERIES.camera_id)
    )
    if series.frame_count != 369:
        raise ValueError("The pinned qualification run requires 369 display frames")
    name = STANDARD[args.model]
    condition = CONDITIONS[name]
    environment: dict[str, object] = {}
    memory: dict[str, object] = {}
    with (
        _cuda_measurements("cuda:0", environment) as cuda,
        sampled_device_peak(cuda, memory),
    ):
        started = perf_counter()
        detector, _ = open_detector(condition, args.assets, graphs=None, parity=None)
        cuda.synchronize()
        load_ms = (perf_counter() - started) * 1000
        timed = TimedDetector(detector, cuda.synchronize)
        started = perf_counter()
        completed = run_series(timed, series, stride=1)
        series_ms = (perf_counter() - started) * 1000
        environment.update(execution())

    expected = {series.key(frame) for frame in series.score_frames}
    if len(timed.step_ms) != series.frame_count or completed.unavailable:
        raise ValueError("The qualification series has missing inputs or outputs")
    archive_dir = args.output / "sequence"
    write_condition(
        archive_dir,
        [completed],
        expected_frames=expected,
        model_id=timed.model_id,
        backend=timed.backend,
        settings={
            "condition": name,
            "qualification_only": True,
            "detector": timed.describe(),
        },
        provenance={
            **environment,
            "queue_run_id": os.environ.get("TENNIS_RUN_ID"),
            "queue_resource": os.environ.get("TENNIS_GPU_RESOURCE"),
        },
    )
    archive = read_condition(archive_dir, expected_frames=expected)
    frames = load_reference_frames(args.cohort, expected_sha256=EVALUATION_SHA256)
    contexts = _frame_context(args.cohort)
    reference = prepare_reference(
        {key: frames[key] for key in expected},
        {key: contexts[key] for key in expected},
        TEMPORAL_POLICY,
    )
    scores = args.output / "scores.json"
    write_json_atomic(
        scores, {**score_condition(archive, reference), "qualification_only": True}
    )
    p50, p95 = np.percentile(timed.step_ms, (50, 95))
    return {
        "schema": "meiji_temporal_pt16_qualification_v1",
        "model": args.model,
        "condition": name,
        "series": {"clip": series.clip_id, "camera": series.camera_id},
        "input_frames": len(timed.step_ms),
        "scoring_images": len(expected),
        "nonfinite_output_observed": False,
        "boundary": "synchronized adapter step including state and host lifecycle, excluding decode",
        "milliseconds": {
            "load": load_ms,
            "reset": timed.reset_ms,
            "first_step": timed.step_ms[0],
            "step_p50": float(p50),
            "step_p95": float(p95),
            "total_step": sum(timed.step_ms),
            "series_with_decode": series_ms,
            "by_source_frame": timed.step_ms,
        },
        "memory": memory,
        "archive_receipt_sha256": dual_sha256(archive_dir / "receipt.json"),
        "score_sha256": dual_sha256(scores),
        "environment": environment,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=STANDARD, required=True)
    for name in ("cohort", "source", "assets", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    configure_threads()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        write_json_atomic(args.output / "summary.json", qualify(args))
    except Exception as error:
        write_json_atomic(
            args.output / "failure.json",
            {"type": type(error).__name__, "error": str(error), **execution()},
        )
        raise


if __name__ == "__main__":
    main()
