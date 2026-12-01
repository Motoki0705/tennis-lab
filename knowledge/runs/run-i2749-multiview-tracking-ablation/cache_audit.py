"""Pin compatible v4 appearance and verify the available support-row feature arrays."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

from benchmark import (
    file_sha256,
    input_options,
    inputs_from_args,
    read_json,
    split_evidence,
    write_json,
)

from src.tennis_scene.multiview_tracking.appearance import read_appearance

CLIP_REID_CHECKPOINT_SHA = (
    "bedc8fcc37f296045df19d901b162dd032bfa85d9b4f2406eff8313536d444dc"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    input_options(parser)
    parser.add_argument("--clip", action="append")
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    if file_sha256(args.checkpoint) != CLIP_REID_CHECKPOINT_SHA:
        raise ValueError("CLIP-ReID checkpoint does not match the frozen profile")
    start = perf_counter()
    clips = inputs_from_args(args).clips(
        names=None if args.clip is None else tuple(args.clip)
    )
    counts: Counter[str] = Counter()
    results = {}
    runtime = set()
    for clip in clips:
        candidates = clip.candidates()
        detections = tuple(det for det, _ in clip.observations(candidates))
        index = read_json(clip.observation_store / "scene.json")
        pins = {
            camera: index["artifacts"].get(f"person_appearance_features/{camera}")
            for camera in clip.source.camera_ids
        }
        appearance = read_appearance(
            clip.observation_store,
            clip.source,
            candidates,
            detections,
            tuple(
                clip.pins["observations"][f"person_detection/{c}"]
                for c in clip.source.camera_ids
            ),
            checkpoint_sha256=CLIP_REID_CHECKPOINT_SHA,
            expected_pins=pins,
        )
        receipt = appearance.diagnostics(candidates)
        for view, row in zip(appearance.views, receipt["views"], strict=True):
            if view.features is not None:
                runtime.add(
                    (
                        view.features.encoder_identity,
                        view.features.preprocessing_identity,
                    )
                )
            counts.update(
                {
                    k: row[k]
                    for k in (
                        "supported",
                        "valid",
                        "artifact_absent",
                        "masked_source_crop",
                    )
                }
            )
        results[clip.name] = {"pins": pins, **receipt}
        print(clip.name, receipt["views"], flush=True)
    if len(runtime) != 1:
        raise ValueError(
            "The experiment requires a common CLIP-ReID encoder and crop identity"
        )
    report = {
        "checkpoint_sha256": CLIP_REID_CHECKPOINT_SHA,
        "counts": counts,
        "clips": results,
        "runtime_identity": sorted(runtime),
        "wall_seconds": perf_counter() - start,
    }
    write_json(args.output / "appearance.json", report)
    if args.clip is None:
        write_json(args.output / "split.json", split_evidence(clips))
    print(counts)


if __name__ == "__main__":
    main()
