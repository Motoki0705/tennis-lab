"""Rebuild Meiji multiview-v6 from the pinned v5 inputs and shared body recipe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

from src.tennis_scene.meiji_v6.identity import GroundTruth
from src.tennis_scene.meiji_v6.inputs import (
    PROGRESS_SHA256,
    V5_MANIFEST_SHA256,
    V5_SUMS_SHA256,
    FixedInputs,
)
from src.tennis_scene.meiji_v6.reconstruction import (
    placement_overrides,
    run_phase,
    work_path,
)
from src.tennis_scene.meiji_v6.release import BALL_FIELDS, build_release, member_hashes
from src.tennis_scene.pipeline.provenance.source_identity import source_commit
from src.tennis_scene.pipeline.storage.clip_store import clip_store_lock
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from src.utils.io import write_json_atomic
from src.utils.paths import PROJECT_ROOT

MEIJI = PROJECT_ROOT / "data/tennis_multiview/processed/meiji_4cam"
BENCHMARKS = MEIJI / "benchmarks"
PUBLIC = BENCHMARKS / "multiview-v6"
PATH_BOUNDARY = NonHydraPathBoundary(
    name="tennis_scene.meiji_v6",
    fields=(
        BoundaryPathField(
            "work",
            PathRole.OUTPUT,
            PathDirection.OUTPUT,
            PathKind.DIRECTORY,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "dataset",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "candidates",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "annotations",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "base_v5",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "base_v4",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
        BoundaryPathField(
            "progress",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "annotation_manifest",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
        ),
        BoundaryPathField(
            "identity_gt",
            PathRole.ARTIFACT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
            allow_role_root=True,
            required=False,
        ),
    ),
)


def _check_inputs(
    inputs: FixedInputs, rows: list[dict[str, Any]], work: Path
) -> dict[str, Any]:
    start = perf_counter()
    clips = {}
    for row in rows:
        clip = inputs.read_clip(row)
        with inputs.checks.open(
            clip.archive, row["exports"]["scene/scene"]["sha256"]
        ) as archive:
            ball = member_hashes(archive, BALL_FIELDS)
        if ball.keys() != set(BALL_FIELDS):
            raise ValueError(f"{clip.key}: expected five fixed v5 ball arrays")
        clips[clip.key] = {
            "split": inputs.splits[clip.key],
            "frames": clip.source.num_frames,
            "source_sha256": clip.pins["source_sha256"],
            "videos": {video.camera_id: video.sha256 for video in clip.source.videos},
            "v5_index_sha256": row["scene"]["sha256"],
            "clip_json_sha256": row["clip_json"]["sha256"],
            "v5_scene_sha256": row["exports"]["scene/scene"]["sha256"],
            "ball_npy_sha256": ball,
            "events_sha256": row["ball_events"]["annotation_sha256"],
            "candidates": clip.candidate.reference,
            "appearance": clip.appearance,
        }
        print(f"{clip.key} fixed inputs verified", flush=True)
    result = {
        "status": "verified",
        "commit": source_commit(),
        "v5_manifest_sha256": V5_MANIFEST_SHA256,
        "v5_sha256sums_sha256": V5_SUMS_SHA256,
        "progress_sha256": PROGRESS_SHA256,
        "seconds": perf_counter() - start,
        "clips": clips,
    }
    write_json_atomic(work_path(work, "check-inputs.json"), result)
    return {
        "status": "verified",
        "clips": len(clips),
        "seconds": result["seconds"],
        "receipt": "check-inputs.json",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=("check-inputs", "prepare", "run", "precompute", "place", "release"),
    )
    parser.add_argument(
        "--work", type=Path, required=True, help="Separate reconstruction work store"
    )
    parser.add_argument("--base-v5", type=Path, default=BENCHMARKS / "multiview-v5")
    parser.add_argument(
        "--base-v4", type=Path, help="Frozen v4 input for the release check"
    )
    parser.add_argument(
        "--dataset", type=Path, required=True, help="i2363 dataset videos directory"
    )
    parser.add_argument(
        "--progress", type=Path, required=True, help="Saved i2363 batch progress.json"
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        required=True,
        help="i2444 frame pose candidate stores",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=MEIJI / "dataset/videos/video_000/clip_000-068_ball_events_v2",
    )
    parser.add_argument(
        "--annotation-manifest",
        type=Path,
        default=BENCHMARKS / "multiview-v3/manifest.json",
    )
    parser.add_argument(
        "--clip",
        action="append",
        help="Full clip ID, repeat for several. Defaults to all 69.",
    )
    parser.add_argument("--placement-profile")
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Use the official V6 destination with a confirmed profile",
    )
    parser.add_argument(
        "--identity-gt",
        type=Path,
        help="Reviewed T2-bound player identity annotations for full assembly",
    )
    parser.add_argument("--identity-gt-sha256")
    parser.add_argument("--identity-visual-review-sha256")
    args = parser.parse_args(argv)
    identity_inputs = (
        args.identity_gt,
        args.identity_gt_sha256,
        args.identity_visual_review_sha256,
    )
    has_identity = all(value is not None for value in identity_inputs)
    if any(value is not None for value in identity_inputs) and not has_identity:
        parser.error(
            "Give --identity-gt, --identity-gt-sha256 and "
            "--identity-visual-review-sha256 together"
        )
    if args.phase != "release" and (
        args.publish or has_identity or args.base_v4 is not None
    ):
        parser.error(
            "--publish, --identity-gt with both pins, and --base-v4 are release options"
        )
    if args.phase != "check-inputs" and args.placement_profile is None:
        parser.error("Select an explicit --placement-profile")
    if args.publish and not has_identity:
        parser.error("Public release requires --identity-gt with both SHA-256 pins")
    try:
        overrides = (
            {}
            if args.phase == "check-inputs"
            else placement_overrides(args.placement_profile, publish=has_identity)
        )
        if args.phase == "release" and args.base_v4 is None:
            args.base_v4 = BENCHMARKS / "multiview-v4"
        paths = {
            field.name: getattr(args, field.name).expanduser().resolve()
            for field in PATH_BOUNDARY.fields
            if getattr(args, field.name) is not None
        }
        work = paths["work"]
        roots = RuntimePathRoots(
            project_root=PROJECT_ROOT,
            data_root=PROJECT_ROOT,
            checkpoint_root=PROJECT_ROOT,
            artifact_root=PROJECT_ROOT,
            output_root=work,
            cache_root=PROJECT_ROOT,
            external_asset_root=PROJECT_ROOT,
        )
        PATH_BOUNDARY.validate(
            paths, resolver=PathResolver(roots), independent_artifact_inputs=True
        )
        protected = [
            BENCHMARKS.resolve(),
            *[path for name, path in paths.items() if name != "work"],
        ]
        if any(
            work.is_relative_to(path) or path.is_relative_to(work) for path in protected
        ):
            raise ValueError(
                "Work store must be separate from all fixed inputs and publication destinations"
            )
        output = (
            PUBLIC.parent.resolve() / PUBLIC.name
            if args.publish
            else work_path(work, "release")
        )
        if output.resolve() != output:
            raise ValueError("Release destination must be a real directory")
        inputs = FixedInputs.read(
            paths["base_v5"],
            paths["progress"],
            paths["dataset"],
            paths["candidates"],
            paths["annotations"],
            paths["annotation_manifest"],
        )
        rows = inputs.select(args.clip)
        with clip_store_lock(work):
            if args.phase == "check-inputs":
                result = _check_inputs(inputs, rows, work)
            elif args.phase == "release":
                gt = (
                    GroundTruth.read(
                        paths["identity_gt"],
                        args.identity_gt_sha256,
                        visual_review_sha256=args.identity_visual_review_sha256,
                    )
                    if has_identity
                    else None
                )
                result = build_release(
                    inputs,
                    rows,
                    paths["base_v4"],
                    work,
                    output,
                    args.placement_profile,
                    gt=gt,
                )
            else:
                evidence = run_phase(
                    inputs,
                    rows,
                    work,
                    args.placement_profile,
                    args.phase,
                    overrides=overrides,
                )
                result = {
                    "status": evidence["status"],
                    "clips": len(evidence["clips"]),
                    "receipt": f"{args.phase}.json",
                    "queue_job": evidence["queue_job"],
                }
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Meiji V6 {args.phase} failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
