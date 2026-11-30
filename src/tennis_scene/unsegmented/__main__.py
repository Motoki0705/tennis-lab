"""Split a synchronized recording into detector-derived reconstruction windows."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from src.tennis_scene.clip_studio.project import ClipSource
from src.tennis_scene.unsegmented.media import (
    WINDOW_REPORT_SCHEMA,
    chunk_windows,
    export_windows,
)
from src.tennis_scene.unsegmented.windows import (
    Window,
    WindowConfig,
    cut_windows,
    flight_spans,
)
from src.utils.checksum import dual_sha256
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathContractError,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    ResolvedBoundaryPaths,
    RuntimePathRoots,
)
from src.utils.io import load_json, write_json_atomic
from src.utils.paths import PROJECT_ROOT

PATH_BOUNDARY = NonHydraPathBoundary(
    name="tennis_scene.unsegmented",
    fields=(
        BoundaryPathField(
            "raw",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "offsets",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "windows",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "dataset",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "checkpoint_root",
            PathRole.CHECKPOINT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "detector_receipt",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "store",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "ball_receipt",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "alignment",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "config",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "base_court",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            required=False,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "output",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.DIRECTORY,
            required=False,
        ),
        BoundaryPathField(
            "report",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.FILE,
            required=False,
        ),
        BoundaryPathField(
            "track",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.FILE,
            required=False,
        ),
    ),
)


def _path_request(args: argparse.Namespace) -> tuple[dict[str, Path], PathResolver]:
    arguments = {
        field.name: value.expanduser().absolute()
        for field in PATH_BOUNDARY.fields
        if (value := getattr(args, field.name, None)) is not None
    }
    if "track" in arguments and arguments["track"].suffix != ".npz":
        track = arguments["track"]
        arguments["track"] = track.with_name(f"{track.name}.npz")
    roots = RuntimePathRoots(
        project_root=PROJECT_ROOT,
        data_root=arguments["raw"].resolve() if "raw" in arguments else PROJECT_ROOT,
        checkpoint_root=(
            arguments["checkpoint_root"].resolve()
            if "checkpoint_root" in arguments
            else PROJECT_ROOT
        ),
        artifact_root=PROJECT_ROOT,
        output_root=(PROJECT_ROOT / "outputs").resolve(),
        cache_root=PROJECT_ROOT,
        external_asset_root=PROJECT_ROOT,
    )
    return arguments, PathResolver(roots)


def _apply_paths(args: argparse.Namespace, paths: ResolvedBoundaryPaths) -> None:
    used = {
        entry.path
        for entry in paths.entries
        if entry.field.direction is PathDirection.INPUT
    }
    for entry in paths.entries:
        field, path = entry.field, entry.path
        if not field.must_exist and path.exists():
            expected = (
                path.is_dir() if field.kind is PathKind.DIRECTORY else path.is_file()
            )
            if not expected:
                raise PathContractError(
                    f"{field.name} must be a {field.kind.value}: {path}"
                )
        if field.direction is PathDirection.OUTPUT:
            if path in used:
                raise PathContractError(f"Output path is already in use: {path}")
            used.add(path)
        setattr(args, field.name, path)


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
    report = None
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
            report["schema"] != WINDOW_REPORT_SCHEMA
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
        window_report=report,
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
        or cfg.cache_source != "execute"
        or any(cfg.component_sources[stage] != "execute" for stage in BALL_STAGES)
    ):
        raise ValueError(
            "Unsegmented ball processing requires model execution; direct annotation and load overrides are unsupported"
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
    receipt_pin = dual_sha256(args.ball_receipt)
    cfg = WindowConfig(**load_json(args.config))
    alignment = load_alignment(args.alignment, args.alignment_sha256)
    assert alignment.geometry is not None
    track, start, end, chunks, binding = triangulate_chunks(
        args.dataset,
        args.video_id,
        args.store,
        args.ball_receipt,
        alignment.geometry.cameras,
    )
    if dual_sha256(args.ball_receipt) != receipt_pin:
        raise ValueError("Ball receipt changed during window selection")
    if args.track is not None:
        args.track.parent.mkdir(parents=True, exist_ok=True)
        with args.track.open("wb") as stream:
            np.savez_compressed(
                stream,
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
            "schema": WINDOW_REPORT_SCHEMA,
            "dataset_id": binding["dataset_id"],
            "video_id": args.video_id,
            "recording": binding["recording"],
            "frame_origin_sec": binding["frame_origin_sec"],
            "range_sec": [start, end],
            "config": asdict(cfg),
            "config_sha256": dual_sha256(args.config),
            "alignment_sha256": args.alignment_sha256,
            "ball_receipt_sha256": receipt_pin,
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

    if args.phase == "release":
        from src.tennis_scene.unsegmented.release import publish_release

        if args.release_name is None:
            raise ValueError("Release needs an explicit versioned --release-name")
        publish_release(args.dataset, args.video_id, args.output, args.release_name)
    else:
        inputs = WindowInputs.open(args.dataset, args.video_id, args.output)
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


def main(argv: list[str] | None = None) -> None:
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
    args = parser.parse_args(argv)
    try:
        arguments, resolver = _path_request(args)
        paths = PATH_BOUNDARY.validate(
            arguments, resolver=resolver, independent_artifact_inputs=True
        )
        _apply_paths(args, paths)
    except PathContractError as error:
        parser.error(str(error))
    args.run(args)


if __name__ == "__main__":
    main()
