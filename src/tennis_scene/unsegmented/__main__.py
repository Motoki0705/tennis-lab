"""Split a synchronized recording into detector-derived reconstruction windows."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from src.tennis_scene.clip_studio.project import ClipSource
from src.tennis_scene.unsegmented.media import chunk_windows, export_windows
from src.tennis_scene.unsegmented.windows import (
    Window,
    WindowConfig,
    cut_windows,
    flight_spans,
)
from src.utils.checksum import dual_sha256
from src.utils.io import load_json, write_json_atomic


def _export(args: argparse.Namespace) -> None:
    offsets = load_json(args.offsets)
    if (
        not isinstance(offsets, dict)
        or len(offsets) < 2
        or any(
            type(v) not in (float, int) or not math.isfinite(v)
            for v in offsets.values()
        )
    ):
        raise ValueError("Offsets must map at least two camera IDs to finite seconds")
    sources = [
        ClipSource((args.raw / f"{key}.mp4").resolve(), key, value)
        for key, value in sorted(offsets.items())
    ]
    if args.windows is None:
        if args.start is None or args.end is None:
            raise ValueError("Chunk export requires both --start and --end")
        ranges = chunk_windows(args.start, args.end, args.chunk_seconds)
        prefix = "chunk"
    else:
        if args.start is not None or args.end is not None:
            raise ValueError("Window export uses the report ranges")
        report = load_json(args.windows)
        if (
            report["schema"] != "unsegmented_windows_v1"
            or report["video_id"] != args.video_id
        ):
            raise ValueError("Window report has the wrong schema or video")
        ranges = [Window(**window) for window in report["windows"]]
        prefix = "window"
    if args.report.resolve().is_relative_to(args.output.resolve()):
        raise ValueError("Export receipt must be outside the media dataset")
    result = export_windows(
        sources,
        ranges,
        dataset_id=args.dataset_id,
        video_id=args.video_id,
        prefix=prefix,
        output=args.output,
        fps=args.fps,
        crf=args.crf,
        workers=args.workers,
    )
    write_json_atomic(args.report, {**result, "offsets_sec": offsets})


def _ball(args: argparse.Namespace) -> None:
    from src.tennis_scene.unsegmented.components import (
        BALL_STAGES,
        execute_components,
        runtime_config,
    )

    cfg = runtime_config(args.checkpoint_root, args.device, args.override)
    if (
        cfg.direct_annotation is not None
        or cfg.ball_method != "model"
        or not cfg.enabled["ball_detection"]
    ):
        raise ValueError(
            "Unsegmented ball processing requires a detector and no direct annotations"
        )
    execute_components(
        args.dataset,
        args.video_id,
        args.output,
        args.report,
        cfg,
        BALL_STAGES,
        keep=BALL_STAGES,
        detector_receipt=args.detector_receipt,
    )


def _windows(args: argparse.Namespace) -> None:
    import numpy as np

    from src.tennis_scene.unsegmented.ball import load_alignment, triangulate_chunks

    began = perf_counter()
    cfg = WindowConfig(**load_json(args.config))
    alignment = load_alignment(args.alignment, args.alignment_sha256)
    assert alignment.geometry is not None
    track, start, end, chunks = triangulate_chunks(
        args.dataset,
        args.video_id,
        args.store,
        args.ball_receipt,
        alignment.geometry.cameras,
    )
    if args.track is not None:
        args.track.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.track,
            times=track.times,
            positions=track.positions,
            valid=track.valid,
            fps=track.fps,
            chunk_starts=track.chunk_starts,
        )
    flights = flight_spans(track, cfg)
    windows = cut_windows(flights, start, end, cfg)
    seconds = sum(w.end_sec - w.start_sec for w in windows)
    write_json_atomic(
        args.report,
        {
            "schema": "unsegmented_windows_v1",
            "video_id": args.video_id,
            "range_sec": [start, end],
            "config": asdict(cfg),
            "config_sha256": dual_sha256(args.config),
            "alignment_sha256": args.alignment_sha256,
            "ball_receipt_sha256": dual_sha256(args.ball_receipt),
            "frames": len(track.times),
            "valid_3d_frames": int(track.valid.sum()),
            "chunks": chunks,
            "flights": len(flights),
            "anchored_flights": sum(f.anchored for f in flights),
            "windows": [asdict(w) for w in windows],
            "window_seconds": seconds,
            "window_fraction": seconds / (end - start),
            "wall_seconds": perf_counter() - began,
        },
    )


def _stage2(args: argparse.Namespace) -> None:
    from src.tennis_scene.unsegmented.stage2 import WindowInputs, run_phase

    inputs = WindowInputs.open(args.dataset, args.video_id, args.output)
    if args.phase == "release":
        from src.tennis_scene.unsegmented.release import publish_release

        if args.release_name is None:
            raise ValueError("Release needs an explicit versioned --release-name")
        publish_release(inputs, args.release_name)
    else:
        run_phase(
            args.phase,
            inputs,
            args.checkpoint_root,
            args.device,
            args.override,
            args.players_per_side,
            args.base_court,
            args.base_court_sha256,
            args.workers,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    export = sub.add_parser("export", help="CPU export of chunks or windows")
    export.set_defaults(run=_export)
    export.add_argument("--raw", type=Path, required=True)
    export.add_argument("--offsets", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--dataset-id", required=True)
    export.add_argument("--start", type=float)
    export.add_argument("--end", type=float)
    export.add_argument("--chunk-seconds", type=float, default=60)
    export.add_argument("--windows", type=Path)
    export.add_argument("--workers", type=int, default=4)
    export.add_argument("--fps", type=float, default=60000 / 1001)
    export.add_argument("--crf", type=int, default=17)

    ball = sub.add_parser("ball", help="Queued detector and 2D ball processing")
    ball.set_defaults(run=_ball)
    ball.add_argument("--dataset", type=Path, required=True)
    ball.add_argument("--checkpoint-root", type=Path, required=True)
    ball.add_argument("--output", type=Path, required=True)
    ball.add_argument("--device", default="cuda")
    ball.add_argument("--override", action="append", default=[])
    ball.add_argument(
        "--detector-receipt",
        type=Path,
        help="CPU-only replay using the pinned detector outputs from the same store",
    )

    windows = sub.add_parser("windows", help="CPU triangulation and candidate windows")
    windows.set_defaults(run=_windows)
    windows.add_argument("--dataset", type=Path, required=True)
    windows.add_argument("--store", type=Path, required=True)
    windows.add_argument("--ball-receipt", type=Path, required=True)
    windows.add_argument("--alignment", type=Path, required=True)
    windows.add_argument("--alignment-sha256", required=True)
    windows.add_argument("--config", type=Path, required=True)
    windows.add_argument("--track", type=Path)
    reconstruct = sub.add_parser(
        "reconstruct", help="Run one phase of window reconstruction"
    )
    reconstruct.set_defaults(run=_stage2)
    reconstruct.add_argument(
        "phase", choices=("court", "observe", "track", "body", "release")
    )
    reconstruct.add_argument("--dataset", type=Path, required=True)
    reconstruct.add_argument("--video-id", required=True)
    reconstruct.add_argument("--output", type=Path, required=True)
    reconstruct.add_argument("--checkpoint-root", type=Path, default=Path("ckpt"))
    reconstruct.add_argument("--device", default="cuda")
    reconstruct.add_argument("--override", action="append", default=[])
    reconstruct.add_argument("--players-per-side", type=int, choices=(1, 2), default=2)
    reconstruct.add_argument("--base-court", type=Path)
    reconstruct.add_argument("--base-court-sha256")
    reconstruct.add_argument("--workers", type=int, default=4)
    reconstruct.add_argument("--release-name")
    for command in (export, ball, windows):
        command.add_argument("--video-id", required=True)
        command.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
