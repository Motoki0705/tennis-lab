"""Replay fixed Stage-1 inputs with optional section reassignment and appearance."""

from __future__ import annotations

import argparse
from time import perf_counter

from benchmark import (
    DIAGNOSIS,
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
from src.tennis_scene.pipeline.artifacts import document_digest, json_value
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef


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
    args = parser.parse_args()
    results = {}
    for clip in inputs_from_args(args).clips(names=DIAGNOSIS):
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
                "diagnostics": json_value(diagnostics),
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
