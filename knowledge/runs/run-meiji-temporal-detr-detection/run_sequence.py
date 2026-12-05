"""Run a fixed temporal condition and score its archived decoder and track rows."""

from __future__ import annotations

import argparse
import subprocess
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import torch
from media_plan import MediaSeries, decode_frames, open_series
from numpy.typing import NDArray
from protocol import (
    COMMON_SCORE,
    EVALUATION_ID,
    EVALUATION_IMAGES,
    EVALUATION_SHA256,
    SOURCE_ID,
    SOURCE_SHA256,
)
from score_baselines import open_reference
from sequence_contract import SequentialDetector, SeriesKey, validate_step_output
from sequence_outputs import (
    CompletedSeries,
    ScoringArchive,
    SeriesLedger,
    read_condition,
    write_condition,
)
from temporal_conditions import CONDITIONS, DECISION, Condition, open_detector

from src.tennis_scene.evaluation.player_pose.scoring import (
    FrameKey,
    Predictions,
    score_players,
)
from src.tennis_scene.evaluation.player_pose.temporal_detection import (
    TemporalReference,
    evaluate_detections,
)
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic

Decoder = Callable[
    [MediaSeries, Sequence[int]], Iterator[tuple[int, NDArray[np.uint8]]]
]
Stream = Literal["raw", "detection_queries", "observed_tracks"]


def run_series(
    detector: SequentialDetector,
    series: MediaSeries,
    stride: int,
    *,
    decode: Decoder = decode_frames,
) -> CompletedSeries:
    """Keep model state and delayed emissions within one clip and camera."""
    key = SeriesKey(series.clip_id, series.camera_id)
    ledger = SeriesLedger(
        series,
        stride,
        lookahead_frames=detector.lookahead_frames,
        reset=lambda: detector.reset(key),
    )
    width, height = series.size_wh
    for frame, image in decode(series, series.inputs(stride)):
        ledger.consume(frame)
        for output in detector.step(image, frame):
            validate_step_output(output, (height, width))
            ledger.record(output)
    for output in detector.flush():
        validate_step_output(output, (height, width))
        ledger.record(output)
    # Both official adapters emit typed rows, including empty rows, at every input.
    return ledger.complete({})


def _select(
    archive: ScoringArchive,
    stream: Stream,
    min_score: float | None,
) -> tuple[dict[FrameKey, Predictions], dict[FrameKey, NDArray[np.int64]] | None]:
    predictions: dict[FrameKey, Predictions] = {}
    track_ids: dict[FrameKey, NDArray[np.int64]] | None = (
        {} if stream == "observed_tracks" else None
    )
    for key, step in archive.frames.items():
        rows = step.tracks if stream == "observed_tracks" else step.raw
        keep = np.ones(rows.scores.shape, dtype=bool)
        if stream == "observed_tracks":
            keep &= step.tracks.origin == 0
        if stream == "detection_queries":
            keep &= step.raw.query_kind == 0
        if min_score is not None:
            keep &= rows.scores >= min_score
        predictions[key] = Predictions(rows.boxes_xyxy[keep], rows.scores[keep])
        if track_ids is not None:
            track_ids[key] = step.tracks.track_ids[keep]
    return predictions, track_ids


def score_condition(
    archive: ScoringArchive, reference: TemporalReference
) -> dict[str, Any]:
    settings = archive.receipt["settings"]
    thresholds = settings["detector"]["thresholds"]
    birth = float(thresholds["birth"])
    if not 0 <= birth <= 1:
        raise ValueError("The official birth threshold must be a probability")
    reports: dict[str, Any] = {}
    streams: tuple[Stream, ...] = ("raw", "observed_tracks", "detection_queries")
    for stream in streams:
        official = None if stream == "observed_tracks" else birth
        reports[stream] = {}
        for mode, threshold in (
            ("official", official),
            ("score_ge_0_50", COMMON_SCORE),
        ):
            predictions, ids = _select(archive, stream, threshold)
            spatial = score_players(reference.frames, predictions)
            temporal = evaluate_detections(reference, predictions, track_ids=ids).report
            overall = spatial["overall"]["detection"]
            shared = temporal["strata"]["overall"]
            if (
                overall["references"] != shared["references"]
                or overall["recall_by_iou"] != shared["recall"]
            ):
                raise ValueError(
                    f"Spatial and temporal matching disagree for {stream}/{mode}"
                )
            reports[stream][mode] = {
                "score_floor_inclusive": threshold,
                "spatial": spatial,
                "temporal": temporal,
            }
    origin = Counter[int]()
    for step in archive.frames.values():
        origin.update(step.tracks.origin.tolist())
    return {
        "schema": "meiji_temporal_detection_scores_v1",
        "condition": settings["condition"],
        "evaluation": {"id": EVALUATION_ID, "manifest_sha256": EVALUATION_SHA256},
        "scoring_images": len(archive.frames),
        "temporal_policy": asdict(reference.policy),
        "official_thresholds": thresholds,
        "official_decoder_score": "Inclusive native birth threshold for both query kinds",
        "official_track_score": "Native lifecycle and result filter, with current decoder origin",
        "native_track_rows_by_origin": {
            "current_decoder": origin[0],
            "held_or_predicted": origin[1],
            "unknown": origin[2],
        },
        "diagnostics": reports,
    }


def execution() -> dict[str, Any]:
    return {
        "execution_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "execution_tracked_changes": bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no"]
            )
        ),
        "torch": str(torch.__version__),
        "torch_threads": torch.get_num_threads(),
        "fp32_precision": {
            "matmul": torch.backends.cuda.matmul.fp32_precision,
            "cudnn": torch.backends.cudnn.fp32_precision,
            "cudnn_conv": torch.backends.cudnn.conv.fp32_precision,
        },
        "opencv": cv2.__version__,
        "opencv_threads": cv2.getNumThreads(),
    }


def configure_threads() -> None:
    torch.set_num_threads(4)
    cv2.setNumThreads(1)


def _fixed_archive(archive: ScoringArchive) -> None:
    receipt = archive.receipt
    settings = receipt["settings"]
    plan = receipt["input"]
    condition = CONDITIONS[settings["condition"]]
    if (
        (receipt["model_id"], receipt["backend"], plan["nominal_stride"])
        != (condition.model, condition.backend, condition.stride)
        or settings["decision"] != DECISION
        or settings["overrides"] != condition.overrides()
        or plan["source"] != {"id": SOURCE_ID, "manifest_sha256": SOURCE_SHA256}
        or len(archive.frames) != EVALUATION_IMAGES
    ):
        raise ValueError("Scoring requires the fixed condition, inputs and full cohort")


def _predict(
    args: argparse.Namespace, condition: Condition, expected: set[FrameKey]
) -> None:
    if (args.output / "sequence").exists():
        raise FileExistsError(args.output / "sequence")
    series = open_series(args.cohort, args.source)
    image_count = sum(len(item.inputs(condition.stride)) for item in series)
    if len(series) != 24 or image_count != (13656 if condition.stride == 1 else 6844):
        raise ValueError("Unexpected count of series or inputs for the fixed cohort")
    detector, evidence = open_detector(
        condition, args.assets, graphs=args.graphs, parity=args.parity
    )
    if (detector.model_id, detector.backend) != (condition.model, condition.backend):
        raise ValueError("The loaded model differs from the selected condition")
    finished = []
    for item in series:
        result = run_series(detector, item, condition.stride)
        finished.append(result)
        print(
            f"{item.clip_id} {item.camera_id} {len(result.emissions)} inputs",
            flush=True,
        )
    write_condition(
        args.output / "sequence",
        finished,
        expected_frames=expected,
        model_id=detector.model_id,
        backend=detector.backend,
        settings={
            "condition": args.condition,
            "decision": DECISION,
            "overrides": condition.overrides(),
            "causal": detector.lookahead_frames == 0,
            "detector": detector.describe(),
        },
        provenance={**execution(), **evidence},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="Condition directory"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    accuracy = commands.add_parser(
        "accuracy", help="Predict the complete cohort, then score"
    )
    accuracy.add_argument("--condition", choices=CONDITIONS, required=True)
    accuracy.add_argument("--source", type=Path, required=True)
    accuracy.add_argument("--assets", type=Path, required=True)
    accuracy.add_argument("--graphs", type=Path)
    accuracy.add_argument("--parity", type=Path)
    commands.add_parser("score", help="Score an existing completed archive on CPU")
    args = parser.parse_args()

    configure_threads()
    reference = open_reference(args.cohort)
    expected = set(reference.frames)
    if args.command == "accuracy":
        _predict(args, CONDITIONS[args.condition], expected)
    source = args.output / "sequence"
    archive = read_condition(source, expected_frames=expected)
    _fixed_archive(archive)
    path = args.output / "accuracy.json"
    write_json_atomic(
        path,
        {
            **score_condition(archive, reference),
            "sequence_receipt_sha256": dual_sha256(source / "receipt.json"),
            "scoring_execution": execution(),
        },
    )
    print(f"Scored {len(archive.frames)} images in {path}", flush=True)


if __name__ == "__main__":
    main()
