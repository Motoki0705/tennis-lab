"""Replay the pinned Meiji v5 comparison on the CPU."""

from __future__ import annotations

import argparse
import resource
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np
import torch

from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.source_identity import (
    source_commit,
    source_digests,
)
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.player_motion_refinement.artificial import (
    DEFAULT_SEED,
    GAP_FRAMES,
    artificial_metrics,
    artificial_windows,
)
from src.tennis_scene.player_motion_refinement.component import refine_player_motion
from src.tennis_scene.player_motion_refinement.contracts import (
    A2_STRENGTHS_S4,
    A2_WINDOWS_S,
    GPConfig,
    HeadingWindowConfig,
    OneEuroConfig,
    RefinementConfig,
)
from src.tennis_scene.player_motion_refinement.geometry import (
    MeshGeometry,
    load_geometry,
)
from src.tennis_scene.player_motion_refinement.metrics import (
    HeadingEvaluator,
    fixed_reprojection,
    natural_metrics,
    reprojection_metrics,
)
from src.tennis_scene.player_motion_refinement.storage import (
    publish_motion,
    read_motion,
)
from src.tennis_scene.player_motion_refinement.v5_replay import (
    BENCHMARK_SHA256,
    EVALUATION_SHA256,
    FACES_SHA256,
    ReplayClip,
    load_replay,
    read_manifest,
)
from src.tennis_scene.player_motion_refinement.validation import (
    verify_validation_record,
)
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    ResolvedBoundaryPaths,
    RuntimePathRoots,
)
from src.utils.io import json_value, write_json_atomic
from src.utils.paths import PROJECT_ROOT

PATH_BOUNDARY = NonHydraPathBoundary(
    name="tennis_scene.player_motion_refinement",
    fields=(
        BoundaryPathField(
            "benchmark",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "manifest",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "tracks",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "faces",
            PathRole.CHECKPOINT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
        ),
        BoundaryPathField(
            "validation_record",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "output",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.DIRECTORY,
            allow_role_root=True,
        ),
    ),
)

CONFIGURATIONS = {
    "E0": RefinementConfig(),
    "E1": RefinementConfig(heading="one_euro"),
    "E2": RefinementConfig(heading="window"),
    "E4": RefinementConfig(gap="linear"),
    "E5": RefinementConfig(gap="gaussian_process"),
    "E6": RefinementConfig(heading="window", gap="gaussian_process"),
}


def compare_clip(
    clip: ReplayClip,
    model: MeshGeometry,
    configurations: dict[str, RefinementConfig],
    output: Path,
    seed: int,
    *,
    heading_evaluator: HeadingEvaluator | None = None,
) -> dict[str, Any]:
    """Process the same natural and artificial inputs for each requested configuration."""
    comparisons: dict[str, dict[str, Any]] = {}
    windows = artificial_windows(clip)
    reprojection = {}
    fixed_count = int((clip.inputs.raw.inlier_views & clip.observed_uv_valid).sum())
    for name, config in configurations.items():
        started = perf_counter()
        motion = refine_player_motion(clip.inputs, model, config)
        refinement_s = perf_counter() - started
        natural = natural_metrics(clip, motion, heading_evaluator=heading_evaluator)
        reprojection[name] = fixed_reprojection(clip, motion)
        natural_s = perf_counter() - started - refinement_s

        tick = perf_counter()
        store_path = (output / name).resolve()
        if not store_path.is_relative_to(output):
            raise ValueError("Comparison store resolves outside the requested output")
        store = ClipStore(store_path, clip.source, memory_entries=0)
        ref = publish_motion(store, motion)
        restored = read_motion(store_path, ref)
        if (
            not np.array_equal(restored.state.mesh_valid, motion.state.mesh_valid)
            or not np.array_equal(restored.state.pose.origin, motion.state.pose.origin)
            or restored.provenance != motion.provenance
        ):
            raise ValueError("Published refinement does not match its readback")
        publication_s = perf_counter() - tick
        del motion, restored

        tick = perf_counter()
        artificial = artificial_metrics(clip, model, config, windows, seed)
        artificial_s = perf_counter() - tick
        comparisons[name] = {
            "artifact": json_value(ref),
            "store": name,
            "config": json_value(config),
            "natural": natural,
            "artificial": artificial,
            "duration_s": {
                "refinement": refinement_s,
                "natural_metrics": natural_s,
                "publication_and_readback": publication_s,
                "artificial": artificial_s,
                "total": perf_counter() - started,
            },
        }
    common = np.logical_and.reduce(
        [np.isfinite(value) for value in reprojection.values()]
    )
    for name, value in reprojection.items():
        comparisons[name]["natural"]["reprojection"] = reprojection_metrics(
            value, common, fixed_count
        )
    timeline = clip.inputs.support.timeline
    return {
        "clip_id": timeline.clip_id,
        "fps": timeline.fps,
        "frames": len(timeline.frames),
        "player_ids": clip.inputs.player_ids.tolist(),
        "model": json_value(clip.inputs.provenance.body_model),
        "source": json_value(clip.inputs.provenance),
        "conditions": comparisons,
        "gap_limit": {
            name: {
                "frames": round(config.gap_limit_s * timeline.fps),
                "seconds": round(config.gap_limit_s * timeline.fps) / timeline.fps,
            }
            for name, config in configurations.items()
        },
    }


def _output_path(output: Path, *input_paths: Path) -> Path:
    output = output.resolve()
    for path in input_paths:
        source = path.resolve()
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError(
                "Comparison output must be separate from all pinned inputs"
            )
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Comparison requires a new or empty directory: {output}")
    return output


def run(args: argparse.Namespace, paths: ResolvedBoundaryPaths) -> dict[str, Any]:
    started = perf_counter()
    benchmark = paths.declared("benchmark").path
    manifest = paths.declared("manifest").path
    tracks = paths.declared("tracks").path
    faces = paths.declared("faces").path
    input_paths = [benchmark, manifest, tracks, faces]
    if "validation_record" in paths:
        input_paths.append(paths.declared("validation_record").path)
    output = _output_path(paths.declared("output").path, *input_paths)
    evaluation = read_manifest(benchmark, manifest)
    allowed = evaluation["splits"][args.split]
    selected = args.clip or allowed
    if (
        not selected
        or len(set(selected)) != len(selected)
        or not set(selected) <= set(allowed)
    ):
        raise ValueError(
            "Every requested clip must occur once in the requested frozen split"
        )
    if tuple(evaluation["artificial_gap_frames"]) != GAP_FRAMES:
        raise ValueError(
            "The artificial gap lengths differ from the fixed evaluation manifest"
        )
    specifications = {
        name: replace(
            CONFIGURATIONS[name],
            one_euro=OneEuroConfig(args.one_euro_cutoff_hz, args.one_euro_beta),
            window=HeadingWindowConfig(args.a2_window_s, args.a2_strength_s4),
            gp=GPConfig(args.gp_context_frames, args.gp_length_s, args.gp_noise_ratio),
        )
        for name in args.config
    }
    code_commit = source_commit()
    code_sha256 = document_digest(source_digests(PROJECT_ROOT / "src"))
    entries = [entry for entry in evaluation["clips"] if entry["clip_id"] in selected]
    settings = {
        "benchmark_manifest_sha256": BENCHMARK_SHA256,
        "evaluation_manifest_sha256": EVALUATION_SHA256,
        "faces_sha256": FACES_SHA256,
        "code_sha256": code_sha256,
        "configurations": json_value(specifications),
        "seed": args.seed,
        "device": "cpu",
        "torch_threads": args.cpu_threads,
        "clip_ids": [entry["clip_id"] for entry in entries],
    }
    validation = None
    if args.split == "test":
        validation = verify_validation_record(
            paths.declared("validation_record").path,
            args.validation_record_sha256,
            settings,
        )
    torch.set_num_threads(args.cpu_threads)
    model: MeshGeometry | None = None
    current_spec: dict[str, Any] | None = None
    receipts = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".player-motion-", dir=output.parent) as temporary:
        staging = Path(temporary) / "comparison"
        for entry in entries:
            tick = perf_counter()
            clip = load_replay(benchmark, entry, tracks, code_commit, code_sha256)
            input_s = perf_counter() - tick
            tick = perf_counter()
            if model is None or current_spec != clip.body_spec:
                model = load_geometry(
                    clip.body_spec, faces, expected_faces_sha256=FACES_SHA256
                )
                current_spec = clip.body_spec
            model_s = perf_counter() - tick
            tick = perf_counter()
            clip_dir = (staging / entry["clip_id"]).resolve()
            if not clip_dir.is_relative_to(staging):
                raise ValueError(
                    "Clip output resolves outside the comparison directory"
                )
            result = compare_clip(clip, model, specifications, clip_dir, args.seed)
            duration = {
                "verified_input": input_s,
                "model": model_s,
                "comparison": perf_counter() - tick,
            }
            result["duration_s"] = duration
            path = clip_dir / "metrics.json"
            write_json_atomic(path, result)
            receipts.append(
                {
                    "clip_id": entry["clip_id"],
                    "metrics": str(path.relative_to(staging)),
                    "duration_s": duration,
                }
            )
            print(f"{entry['clip_id']} {duration}", flush=True)
            del clip
        report = {
            "schema": "player_motion_comparison_v1",
            **settings,
            "code_commit": code_commit,
            "split": args.split,
            "validation_record": validation,
            "clips": receipts,
            "elapsed_s": perf_counter() - started,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        write_json_atomic(staging / "metrics.json", report)
        staging.rename(output)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark", type=Path, required=True, help="multiview-v5 dataset root"
    )
    parser.add_argument(
        "--manifest", type=Path, required=True, help="D0 evaluation-manifest.json"
    )
    parser.add_argument(
        "--tracks",
        type=Path,
        required=True,
        help="integrated upstream tracking store root",
    )
    parser.add_argument(
        "--faces", type=Path, required=True, help="pinned neutral SMPL topology"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument(
        "--validation-record",
        type=Path,
        help="JSON file fixing test settings and adoption thresholds on validation",
    )
    parser.add_argument(
        "--validation-record-sha256",
        help="SHA-256 of the validation record registered before test evaluation",
    )
    parser.add_argument(
        "--clip", action="append", help="Restrict the specified split to this clip ID"
    )
    parser.add_argument(
        "--config", action="append", choices=CONFIGURATIONS, required=True
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--one-euro-cutoff-hz", type=float, default=1.0)
    parser.add_argument("--one-euro-beta", type=float, default=0.7)
    parser.add_argument("--a2-window-s", type=float, choices=A2_WINDOWS_S, default=0.15)
    parser.add_argument(
        "--a2-strength-s4", type=float, choices=A2_STRENGTHS_S4, default=4e-6
    )
    parser.add_argument("--gp-context-frames", type=int, choices=(3, 6), default=6)
    parser.add_argument(
        "--gp-length-s", type=float, choices=(0.04, 0.08, 0.12), default=0.08
    )
    parser.add_argument("--gp-noise-ratio", type=float, default=0.01)
    args = parser.parse_args(argv)
    if args.split == "test":
        if args.validation_record is None or not args.validation_record_sha256:
            parser.error(
                "--split test requires --validation-record and --validation-record-sha256"
            )
    elif (
        args.validation_record is not None or args.validation_record_sha256 is not None
    ):
        parser.error("Validation record arguments require --split test")
    if len(set(args.config)) != len(args.config) or args.cpu_threads < 1:
        parser.error(
            "Configurations must be distinct and --cpu-threads must be positive"
        )
    path_args = {
        "benchmark": args.benchmark.expanduser().resolve(),
        "manifest": args.manifest.expanduser().resolve(),
        "tracks": args.tracks.expanduser().resolve(),
        "faces": args.faces.expanduser().resolve(),
        "output": args.output.expanduser().resolve(),
    }
    if args.validation_record is not None:
        path_args["validation_record"] = args.validation_record.expanduser().resolve()
    roots = RuntimePathRoots(
        project_root=PROJECT_ROOT,
        data_root=path_args["benchmark"],
        checkpoint_root=path_args["faces"].parent,
        artifact_root=PROJECT_ROOT,
        output_root=path_args["output"],
        cache_root=PROJECT_ROOT,
        external_asset_root=PROJECT_ROOT,
    )
    paths = PATH_BOUNDARY.validate(
        path_args, resolver=PathResolver(roots), independent_artifact_inputs=True
    )
    report = run(args, paths)
    print(
        f"Compared {len(report['clips'])} clips on CPU in {report['elapsed_s']:.2f} s"
    )


if __name__ == "__main__":
    main()
