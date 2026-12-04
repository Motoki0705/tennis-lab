"""Score the archived Meiji camera-local StrongSORT++ observations."""

from __future__ import annotations

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from protocol import COMMON_SCORE, EVALUATION_SHA256, RUN_DIR
from score_baselines import open_reference

from src.tennis_scene.evaluation.player_pose.bundle import load_manifest
from src.tennis_scene.evaluation.player_pose.scoring import FrameKey, Predictions
from src.tennis_scene.evaluation.player_pose.temporal_detection import (
    evaluate_detections,
)
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_tracking import (
    PersonTrackingOutput,
)
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic

UPSTREAM_HEAD = "61fef16091952b5c0df06f89b32603656a29a745"
UPSTREAM_SHA256 = "210b689f9df7c6a1e2c133482bfc17410fd6ef68674e512962a633ef1d931113"
PINS_SHA256 = "aff34f8ef5c3217b5122ef1d8f7feb1c6ffed61340e130247d6f871eb30f8ad5"
COMPONENTS = {
    "person_detection": ("person_detections", 2),
    "person_pose_features": ("person_pose_features", 2),
    "person_appearance_features": ("person_appearance_features", 4),
    "person_tracking": ("person_tracks", 7),
}


def load_track_pins(path: Path) -> dict[tuple[str, str], str]:
    data = path.read_bytes()
    if sha256(data).hexdigest() != PINS_SHA256:
        raise ValueError("Standard tracking pin CSV differs from the archived subset")
    return {
        (row["clip_id"], row["node"]): row["artifact_id"]
        for row in csv.DictReader(data.decode().splitlines())
    }


def observed_predictions(
    clip_id: str,
    scoring_frames: list[int],
    detections: PersonDetectionOutput,
    tracks: PersonTrackingOutput,
) -> tuple[dict[FrameKey, Predictions], dict[FrameKey, NDArray[np.int64]]]:
    """Join observations to their detection score in the same source frame."""
    source_rows = detections.source_rows
    evidence = tracks.evidence
    if (
        source_rows is None
        or evidence is None
        or tracks.reconstruction is None
        or detections.camera_id != tracks.camera_id
        or tracks.observed.shape[1] != len(detections.frame_offsets) - 1
        or (tracks.track_ids < 0).any()
    ):
        raise ValueError(
            "Expected camera-aligned tracks with observation and GSI evidence"
        )

    track_rows, frames = np.nonzero(tracks.observed)
    observed_sources = evidence.detection_rows[track_rows, frames]
    rows = np.searchsorted(source_rows, observed_sources)
    if (
        (rows >= len(source_rows)).any()
        or not np.array_equal(source_rows[rows], observed_sources)
        or len(np.unique(rows)) != len(rows)
        or (rows < detections.frame_offsets[frames]).any()
        or (rows >= detections.frame_offsets[frames + 1]).any()
        or not np.array_equal(
            detections.boxes_xyxy[rows], tracks.boxes_xyxy[track_rows, frames]
        )
    ):
        raise ValueError(
            "Track observation does not identify an exact detection in its source frame"
        )
    scores = np.zeros(tracks.observed.shape, dtype=np.float32)
    scores[track_rows, frames] = detections.confidence[rows]

    predictions, ids = {}, {}
    for frame in scoring_frames:
        key = FrameKey(clip_id, tracks.camera_id, frame)
        observed = tracks.observed[:, frame]
        predictions[key] = Predictions(
            tracks.boxes_xyxy[observed, frame], scores[observed, frame]
        )
        ids[key] = tracks.track_ids[observed]
    return predictions, ids


def _camera_artifacts(
    store: StoreReader, camera: str, pins: dict[tuple[str, str], str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    descriptors, references = {}, {}
    for kind, schema in COMPONENTS.items():
        node = f"{kind}/{camera}"
        ref = store.references[node]
        if (ref["schema"], ref["version"]) != schema or ref["artifact_id"] != pins[
            (store.source["clip_id"], node)
        ]:
            raise ValueError(
                f"Unexpected original #2363 artifact for {store.source['clip_id']}/{node}"
            )
        descriptor = store.descriptor(node)
        if (
            descriptor["status"] != "complete"
            or descriptor["payload"]["camera_id"] != camera
        ):
            raise ValueError(f"Incomplete or misaligned artifact for {node}")
        descriptors[kind], references[kind] = descriptor, ref

    detection = references["person_detection"]
    tracking_deps = {
        "appearance": references["person_appearance_features"],
        "detections": detection,
        "poses": references["person_pose_features"],
    }
    if (
        descriptors["person_tracking"]["dependencies"] != tracking_deps
        or descriptors["person_pose_features"]["dependencies"]
        != {"detections": detection}
        or descriptors["person_appearance_features"]["dependencies"]
        != {"detections": detection}
    ):
        raise ValueError(
            f"Superseded tracking dependency for {store.source['clip_id']}/{camera}"
        )
    return descriptors, references


def _settings(identities: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for kind, role in (
        ("person_detection", "detector"),
        ("person_pose_features", "pose"),
        ("person_appearance_features", "encoder"),
    ):
        settings = identities[kind]
        model = settings["models"][role]
        runtime = model["settings"]
        (engine,) = runtime["engines"]
        result[kind] = {
            "architecture": model["architecture"],
            "checkpoint_sha256": model["assets"]["checkpoint"]["sha256"],
            "engine_sha256": engine["plan_sha256"],
            "engine_input_profile": engine["profiles"]["pixels"],
            "backend": runtime["backend"],
            "precision": runtime["precision"],
            "batch_size": runtime["batch_size"],
        }
    detection = identities["person_detection"]
    result["person_detection"].update(
        scope=detection["scope"],
        runtime=detection["runtime"],
        merge_duplicates=detection["merge_duplicates"],
    )
    result["person_pose_features"].update(
        flip_test=identities["person_pose_features"]["runtime"]["flip_test"],
        bbox_enlarge=identities["person_pose_features"]["bbox_enlarge"],
    )
    appearance = identities["person_appearance_features"]
    result["person_appearance_features"].update(
        pose_prompt=appearance["pose_prompt"],
        min_appearance_height_px=appearance["min_appearance_height_px"],
    )
    tracking = identities["person_tracking"]
    result["person_tracking"] = {
        "profile": tracking["profile"],
        "aflink_checkpoint_sha256": tracking["assets"]["aflink"]["sha256"],
        "boxes": tracking["boxes"],
    }
    return result


def score_archive(bundle: Path, archive: Path, pin_path: Path) -> dict[str, Any]:
    pins = load_track_pins(pin_path)
    manifest = load_manifest(bundle, expected_sha256=EVALUATION_SHA256)
    reference = open_reference(bundle)
    receipt_path = RUN_DIR.with_name("run-i2363-trt-player-video") / "full-video.json"
    receipt = json.loads(receipt_path.read_bytes())
    dataset = archive / "inputs/dataset"
    dataset_sha = dual_sha256(dataset / "dataset.json")
    if dataset_sha != receipt["dataset"]["manifest_sha256"]:
        raise ValueError("Dataset manifest differs from the #2363 receipt")
    predictions, track_ids, series = {}, {}, {}
    identities = {}
    for clip in manifest["clips"]:
        clip_id = clip["clip_id"]
        video_id, clip_name = clip_id.split("/")
        directory = dataset / "videos" / video_id / "clips" / clip_name
        index = directory / "annotations/tennis_scene/scene.json"
        index_sha = dual_sha256(index)
        store = StoreReader(index)
        if (
            store.source["clip_id"] != clip_id
            or store.camera_ids != tuple(clip["camera_ids"])
            or store.source_sha256 != clip["source_scene_index"]["source_sha256"]
        ):
            raise ValueError(f"Scene source differs from the cohort for {clip_id}")

        for video, pin in zip(
            store.source["videos"], clip["source_videos"], strict=True
        ):
            camera = video["camera_id"]
            series_key = f"{clip_id}/{camera}"
            media = directory / "media" / f"{camera}.mp4"
            if (
                any(
                    video[key] != pin[key]
                    for key in ("camera_id", "sha256", "num_frames", "fps")
                )
                or video["num_frames"] != clip["source_frames"]
                or (video["width"], video["height"]) != (clip["width"], clip["height"])
                or dual_sha256(media) != pin["sha256"]
            ):
                raise ValueError(
                    f"Media or frame metadata differs from the cohort for {series_key}"
                )
            descriptors, refs = _camera_artifacts(store, camera, pins)
            det, track = (
                descriptors[key] for key in ("person_detection", "person_tracking")
            )
            detections = ArtifactCodec(PersonDetectionOutput).load(
                det["payload"],
                (store.root / refs["person_detection"]["path"]).parent,
                det["arrays"],
            )
            tracks = ArtifactCodec(PersonTrackingOutput).load(
                track["payload"],
                (store.root / refs["person_tracking"]["path"]).parent,
                track["arrays"],
            )
            if len(detections.frame_offsets) != video["num_frames"] + 1:
                raise ValueError(f"Incomplete source-frame axis for {series_key}")
            scoring_frames = clip["evaluation_frames"]
            rows, ids = observed_predictions(
                clip_id, scoring_frames, detections, tracks
            )
            predictions.update(rows)
            track_ids.update(ids)
            current = {
                name: desc["identity"]["settings"] for name, desc in descriptors.items()
            }
            if not identities:
                identities = current
            elif current != identities:
                raise ValueError(f"Mixed detector or tracker settings at {series_key}")
            series[series_key] = {
                "media_sha256": pin["sha256"],
                "source_frames": video["num_frames"],
                "scene_source_sha256": store.source_sha256,
                "scene_index_sha256": index_sha,
                "observed_track_rows": int(tracks.observed.sum()),
                "scoring_images": len(scoring_frames),
                "scoring_track_rows": sum(len(row.scores) for row in rows.values()),
                "artifacts": {
                    name: {
                        "artifact_id": ref["artifact_id"],
                        "descriptor_sha256": ref["sha256"],
                        "schema": ref["schema"],
                        "version": ref["version"],
                    }
                    for name, ref in refs.items()
                },
                "verified_array_sha256": {
                    kind: {
                        name: array["sha256"] for name, array in desc["arrays"].items()
                    }
                    for kind, desc in (
                        ("person_detection", det),
                        ("person_tracking", track),
                    )
                },
            }
        store.assert_unchanged()
        if dual_sha256(index) != index_sha:
            raise ValueError(
                f"Scene index changed during scoring input reads for {clip_id}"
            )

    results = {}
    for policy, cutoff in (("official", None), ("score_ge_0_50", COMMON_SCORE)):
        scored = evaluate_detections(
            reference, predictions, min_score=cutoff, track_ids=track_ids
        ).report
        results[policy] = {
            "post_tracking_score_cutoff": cutoff,
            "overall": scored["strata"]["overall"],
            "identity": scored["identity"],
            "crossing": scored["crossing"],
        }
    return {
        "schema": "meiji_standard_track_identity_v1",
        "source_run": {
            "head": receipt["commit"],
            "receipt_sha256": dual_sha256(receipt_path),
            "dataset_manifest_sha256": dataset_sha,
            "upstream_ids_head": UPSTREAM_HEAD,
            "upstream_ids_sha256": UPSTREAM_SHA256,
        },
        "evaluation_manifest_sha256": EVALUATION_SHA256,
        "source_manifest_sha256": manifest["source_benchmark"]["manifest_sha256"],
        "scoring_images": len(predictions),
        "settings": _settings(identities),
        "series": series,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument(
        "--archive", type=Path, required=True, help="Original i2363-all-v1 output root"
    )
    parser.add_argument("--pins", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    write_json_atomic(args.output, score_archive(args.cohort, args.archive, args.pins))


if __name__ == "__main__":
    main()
