"""Verify the fixed-settings T2 replay against the recorded artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter
from typing import Any

from benchmark import (
    CHECKSUMS_SHA,
    DEV,
    DIAGNOSIS,
    MANIFEST_SHA,
    TEST,
    compare_fields,
    input_options,
    inputs_from_args,
    occupancy,
    read_json,
    require_sha256,
    write_json,
)
from evaluate import load_labels, score
from replay import prepare_clip, require_round_trip

from src.tennis_scene.multiview_tracking.storage import publish_tracks, read_tracks
from src.tennis_scene.multiview_tracking.tracking import (
    prepare_reassignment,
    solve_tracking,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.source_identity import source_digests
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef
from src.utils.io import json_value


def graph_evidence(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    old_graph, new_graph = (
        descriptor["provenance"]["observation_reassignment"]
        for descriptor in (old, new)
    )
    before, after = (
        {tuple(h["candidates"]): h["status"] for h in graph["hypotheses"]}
        for graph in (old_graph, new_graph)
    )
    return {
        "before_sha256": old_graph["graph_sha256"],
        "after_sha256": new_graph["graph_sha256"],
        "status_changes": [
            {"candidates": pair, "before": before.get(pair), "after": after.get(pair)}
            for pair in sorted(before.keys() | after.keys())
            if before.get(pair) != after.get(pair)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    input_options(parser)
    parser.add_argument("--recorded", type=Path, required=True)
    args = parser.parse_args()
    implementation = source_digests(Path("src/tennis_scene/multiview_tracking"))

    receipts = {}
    for group, relative, report in (
        ("structural", "structural", "replay.json"),
        ("diagnostic", "diagnostic/replay", "replay.json"),
        ("dev", "dev", "dev.json"),
        ("test", "test", "test.json"),
    ):
        root = args.recorded / relative
        document = read_json(root / report)
        receipts[group] = (root, document.get("clips", document))

    clips = {}
    for clip in inputs_from_args(args).clips():
        start = perf_counter()
        group = (
            "diagnostic"
            if clip.name in DIAGNOSIS
            else "dev"
            if clip.name in DEV
            else "test"
            if clip.name in TEST
            else "structural"
        )
        root, recorded = receipts[group]
        old_ref = ArtifactRef(**recorded[clip.name]["T2"]["tracks"])
        old_dir = root / "T2" / clip.source.clip_id
        require_sha256(old_dir / old_ref.path, old_ref.sha256)
        before = read_tracks(old_dir, expected_artifact_id=old_ref.artifact_id)
        old_descriptor = read_json(old_dir / old_ref.path)

        stage, views = prepare_clip(clip)
        plan = prepare_reassignment(stage, views)
        after, details = solve_tracking(stage, reassignment=plan)
        if details is None:
            raise ValueError("Reassignment diagnostics are required")
        target = args.output / "T2" / clip.source.clip_id
        new_ref = publish_tracks(
            target,
            clip.source,
            ArtifactRef(**clip.pins["candidates"]),
            stage.config,
            after,
            details,
        )
        require_round_trip(
            after, read_tracks(target, expected_artifact_id=new_ref.artifact_id)
        )
        new_descriptor = read_json(target / new_ref.path)

        old_counts, old_measured = occupancy(before)
        new_counts, new_measured = occupancy(after)
        differences = compare_fields(after, before)
        scored = None
        if group != "structural":
            gt = args.recorded / "ground_truth" / f"{clip.name}.json"
            if group == "diagnostic":
                gt = Path(__file__).with_name("clip_014_diagnostic_labels.json")
            names, frames = load_labels(
                gt,
                stage.candidates,
                clip.source.clip_id,
                clip.pins["candidates"]["sha256"],
            )
            old_metrics, new_metrics = (
                score(names, frames, before),
                score(names, frames, after),
            )
            scored = {
                "changed_metrics": [
                    key for key in old_metrics if old_metrics[key] != new_metrics[key]
                ],
                "before_sha256": document_digest(old_metrics),
                "after_sha256": document_digest(new_metrics),
                "confirmed_correct_frames": [
                    len(row["confirmed_correct_frames"])
                    for row in (old_metrics, new_metrics)
                ],
                "idf1": [old_metrics["idf1"], new_metrics["idf1"]],
                "hota": [old_metrics["hota"], new_metrics["hota"]],
            }

        clips[clip.name] = {
            "group": group,
            "before": json_value(old_ref),
            "after": json_value(new_ref),
            "before_arrays_sha256": document_digest(old_descriptor["arrays"]),
            "after_arrays_sha256": document_digest(new_descriptor["arrays"]),
            "graph": graph_evidence(old_descriptor, new_descriptor),
            "different_track_fields": differences,
            "measured_four": [
                int((values == 4).sum()) for values in (old_measured, new_measured)
            ],
            "including_predicted_four": [
                int((values == 4).sum()) for values in (old_counts, new_counts)
            ],
            "solver": json_value(details.solver),
            "score": scored,
            "seconds": perf_counter() - start,
        }
        print(clip.name, group, differences, new_ref.sha256, flush=True)
    if implementation != source_digests(Path("src/tennis_scene/multiview_tracking")):
        raise ValueError("Tracking sources changed during verification")
    write_json(
        args.output / "verification.json",
        {
            "manifest_sha256": MANIFEST_SHA,
            "checksums_sha256": CHECKSUMS_SHA,
            "tracking_implementation_sha256": document_digest(implementation),
            "clips": clips,
        },
    )


if __name__ == "__main__":
    main()
