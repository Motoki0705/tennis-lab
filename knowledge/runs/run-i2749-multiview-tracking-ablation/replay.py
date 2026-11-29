"""Replay fixed Stage-1 inputs with optional section reassignment and appearance."""

from __future__ import annotations

import argparse
from time import perf_counter

from benchmark import (
    DIAGNOSIS,
    TEST,
    Clip,
    compare_fields,
    input_options,
    inputs_from_args,
    occupancy,
    write_json,
)
from review import cameras

from src.tennis_scene.multiview_tracking.fragments import FragmentIntegration
from src.tennis_scene.multiview_tracking.reassignment import ReprojectionViews
from src.tennis_scene.multiview_tracking.schema import PoseTracks, TrackingConfig
from src.tennis_scene.multiview_tracking.storage import publish_tracks, read_tracks
from src.tennis_scene.multiview_tracking.tracking import (
    TrackingStage,
    prepare_reassignment,
    prepare_tracking,
    solve_tracking,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef
from src.utils.io import json_value


def prepare_clip(clip: Clip) -> tuple[TrackingStage, ReprojectionViews]:
    candidates = clip.candidates()
    pairs = clip.observations(candidates)
    views = ReprojectionViews(
        cameras(clip),
        tuple(det.boxes_xyxy for det, _ in pairs),
        tuple(pose.keypoints for _, pose in pairs),
        document_digest(
            {
                "cameras": clip.pins["alignment"],
                "observations": clip.pins["observations"],
            }
        ),
    )
    return prepare_tracking(
        candidates, fps=clip.source.fps, config=TrackingConfig(2)
    ), views


def require_round_trip(left: PoseTracks, right: PoseTracks) -> None:
    differences = compare_fields(left, right)
    if differences:
        raise ValueError(f"PoseTracks round trip disagrees in {differences}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    input_options(parser)
    parser.add_argument(
        "--nonholdout-structural",
        action="store_true",
        help="Check T0/T2 observation and solver contracts outside the reserved test clips",
    )
    args = parser.parse_args()
    results = {}
    for clip in inputs_from_args(args).clips(
        names=None if args.nonholdout_structural else DIAGNOSIS
    ):
        if args.nonholdout_structural and clip.name in TEST:
            continue
        start_tracking = perf_counter()
        stage, views = prepare_clip(clip)
        stage_seconds = perf_counter() - start_tracking
        plan = prepare_reassignment(stage, views)
        output = {}
        for variant, options in (("T0", None), ("T2", plan)):
            start = perf_counter()
            tracks, diagnostics = solve_tracking(stage, reassignment=options)
            elapsed = perf_counter() - start
            if not isinstance(diagnostics, FragmentIntegration):
                raise ValueError("Run requires Stage-2 diagnostics")
            if variant == "T0":
                require_round_trip(tracks, clip.archived_tracks())
            root = args.output / variant / clip.source.clip_id
            ref = publish_tracks(
                root,
                clip.source,
                ArtifactRef(**clip.pins["candidates"]),
                stage.config,
                tracks,
                diagnostics,
            )
            require_round_trip(
                tracks, read_tracks(root, expected_artifact_id=ref.artifact_id)
            )
            counts, measured = occupancy(tracks)
            output[variant] = {
                "tracks": json_value(ref),
                "frames_with_four_measured": int((measured == 4).sum()),
                "frames_with_four_including_predictions": int((counts == 4).sum()),
                "all_original_candidates": int(tracks.observed.sum()),
                "tracking_seconds": stage_seconds + elapsed,
                "diagnostics": json_value(diagnostics)
                if not args.nonholdout_structural
                else {
                    "solver": json_value(diagnostics.solver),
                    "timing": json_value(diagnostics.timing),
                    "selected_tracks": tracks.selection.selected_track_ids,
                    "split_objective_difference": (
                        diagnostics.reassignment["max_split_objective_difference"]
                        if diagnostics.reassignment is not None
                        else None
                    ),
                    "graph_sha256": (
                        diagnostics.reassignment["graph_sha256"]
                        if diagnostics.reassignment is not None
                        else None
                    ),
                },
            }
        results[clip.name] = output
    write_json(args.output / "replay.json", results)
    for clip_name, variants in results.items():
        for name, data in variants.items():
            print(
                clip_name,
                name,
                data["frames_with_four_measured"],
                data["tracks"]["sha256"],
                flush=True,
            )


if __name__ == "__main__":
    main()
