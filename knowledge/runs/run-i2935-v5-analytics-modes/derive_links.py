"""Replay the production linker on the release's tracked detector rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from src.tennis_scene.analytics.point_outcome.inputs import read_unlabeled_observations
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    CLIP_DIMENSION,
    PersonAppearanceFeaturesOutput,
    PersonPoseFeaturesOutput,
    require_alignment,
)
from src.tennis_scene.pipeline.components.people.player_identity_features import (
    SAMPLES_PER_CAMERA,
    box_weights,
    equally_spaced,
)
from src.tennis_scene.pipeline.contracts import SourceVideo
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec, unpack_value
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.tennis_scene.player_identity.descriptors import aggregate_samples
from src.tennis_scene.player_identity.export import write_identity_outputs
from src.tennis_scene.player_identity.linking import ClipDescriptors, link_players
from src.tennis_scene.player_identity.linking_config import (
    CLIP_CACHED,
    PlayerIdentityLinkingConfig,
)
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic

T = TypeVar("T")


def component(
    directory: Path,
    ref: dict[str, Any],
    node: str,
    pin: str,
    output_type: type[T],
) -> tuple[T, dict[str, Any]]:
    desc = read_component_descriptor(directory, ref, node=node, source_sha256=pin)
    return ArtifactCodec(output_type).load(
        desc["payload"],
        (directory / ref["path"]).resolve().parent,
        desc["arrays"],
    ), desc


def descriptors(
    root: Path,
    tracking_root: Path,
    row: dict[str, Any],
) -> tuple[ClipDescriptors, dict[str, Any]]:
    clip_id = row["clip_id"]
    video_id, name = clip_id.split("/")
    index_ref = row["scene"]
    index_path = (root / index_ref["path"]).resolve()
    index = read_pinned_json(index_path, index_ref["sha256"])
    pin = index["source_sha256"]
    ref = index["artifacts"]["multiview_scene_inputs"]
    tracked = read_component_descriptor(
        index_path.parent, ref, node="multiview_scene_inputs", source_sha256=pin
    )
    people = tracked["payload"]["people"]
    track_evidence = unpack_value(
        {"rows": people["source_rows"], "ids": people["grouped"]["identities"]},
        (index_path.parent / ref["path"]).parent,
        tracked["arrays"],
    )
    cached = (
        tracking_root
        / "videos"
        / video_id
        / "clips"
        / name
        / "annotations"
        / "tennis_scene"
    ).resolve()
    active = json.loads((cached / "scene.json").read_bytes())
    if (
        active["source_sha256"] != pin
        or active["source"]["clip_id"] != clip_id
        or active["artifacts"]["multiview_scene_inputs"] != ref
    ):
        raise ValueError(f"{clip_id}: cached tracking differs from the pinned release")
    sources = [
        SourceVideo(**{**item, "path": Path(item["path"])})
        for item in index["source"]["videos"]
    ]
    observed = read_unlabeled_observations(root, row, extra_columns=("human_kp_vis",))
    ids = observed.arrays["player_track_ids"]
    visibility = observed.arrays["human_kp_vis"]
    rows = track_evidence["rows"]
    if (
        not np.array_equal(ids, track_evidence["ids"])
        or rows.shape != (len(ids), len(sources), observed.frames)
        or (visibility[rows < 0] != 0).any()
    ):
        raise ValueError(
            f"{clip_id}: tracked source rows differ from the observed scene"
        )
    shape = (len(ids), len(sources), SAMPLES_PER_CAMERA)
    vectors = np.zeros((*shape, 1, CLIP_DIMENSION), np.float32)
    valid = np.zeros((*shape, 1), bool)
    weights = np.zeros(shape, np.float32)
    identities = set()
    evidence: dict[str, Any] = {
        "clip_id": clip_id,
        "tracking_sha256": ref["sha256"],
        "cameras": {},
    }
    pins = tracked["payload"]["pins"]["observations"]
    for v, video in enumerate(sources):
        camera = video.camera_id
        det_node = f"person_detection/{camera}"
        pose_node = f"person_pose_features/{camera}"
        feat_node = f"person_appearance_features/{camera}"
        det_ref, pose_ref = pins[det_node], pins[pose_node]
        feat_ref = active["artifacts"][feat_node]
        detections, _ = component(cached, det_ref, det_node, pin, PersonDetectionOutput)
        poses, _ = component(cached, pose_ref, pose_node, pin, PersonPoseFeaturesOutput)
        appearance, descriptor = component(
            cached, feat_ref, feat_node, pin, PersonAppearanceFeaturesOutput
        )
        if descriptor["dependencies"].get("detections") != det_ref:
            raise ValueError(
                f"{clip_id}/{camera}: CLIP rows use a different detector generation"
            )
        source_rows = require_alignment(video, detections, poses, appearance)
        frames, players = np.nonzero(rows[:, v, :].T >= 0)
        offsets = rows[players, v, frames]
        if (
            len(np.unique(offsets)) != len(offsets)
            or (offsets < detections.frame_offsets[frames]).any()
            or (offsets >= detections.frame_offsets[frames + 1]).any()
            or not np.array_equal(source_rows[offsets], offsets)
        ):
            raise ValueError(
                f"{clip_id}/{camera}: a selected detector row is reused or out of frame"
            )
        identities.add(
            (
                appearance.encoder,
                appearance.encoder_identity,
                appearance.preprocessing_identity,
            )
        )
        evidence["cameras"][camera] = {
            node: item["sha256"]
            for node, item in (
                (det_node, det_ref),
                (pose_node, pose_ref),
                (feat_node, feat_ref),
            )
        }
        for p, player_rows in enumerate(rows[:, v, :]):
            detected = np.flatnonzero(
                (player_rows >= 0) & visibility[p, v].any(axis=-1)
            )
            sampled = equally_spaced(
                detected[appearance.appearance_valid[player_rows[detected]]]
            )
            for k, frame in enumerate(sampled):
                offset = player_rows[frame]
                start, stop = detections.frame_offsets[frame : frame + 2]
                others = np.arange(start, stop) != offset
                weights[p, v, k] = box_weights(
                    detections.boxes_xyxy[offset],
                    detections.boxes_xyxy[start:stop][others],
                    video,
                    float((visibility[p, v, frame] > 0).mean()),
                )
                vectors[p, v, k, 0] = appearance.embeddings[offset]
                valid[p, v, k, 0] = True
    if len(identities) != 1:
        raise ValueError(f"{clip_id}: camera CLIP encoders or preprocessing differ")
    feature_identity = document_digest(
        {
            "appearance": identities.pop(),
            "sampling": "tracked_detection_rows_spaced4_v1",
        }
    )
    appearance = aggregate_samples(
        ids,
        tuple(video.camera_id for video in sources),
        CLIP_CACHED,
        feature_identity,
        vectors,
        valid,
        weights,
    )
    clip = read_pinned_json(root / row["clip_json"]["path"], row["clip_json"]["sha256"])
    return ClipDescriptors(clip_id, clip["global_start_sec"], appearance), evidence


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("release", type=Path)
    parser.add_argument("manifest_sha256")
    parser.add_argument("tracking_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    release = read_pinned_json(args.release / "manifest.json", args.manifest_sha256)
    config = PlayerIdentityLinkingConfig.preset("match_default")
    inputs, evidence = zip(
        *(
            descriptors(args.release, args.tracking_root, row)
            for row in release["clips"]
        ),
        strict=True,
    )
    scope = f"meiji_4cam/{inputs[0].clip_id.split('/')[0]}"
    result = link_players(inputs, config, identity_scope=scope)
    args.output.mkdir(parents=True, exist_ok=False)
    pins = write_identity_outputs(
        args.output, result, config, base_manifest_sha256=args.manifest_sha256
    )
    write_json_atomic(
        args.output / "tracking-inputs.json",
        {
            "manifest_sha256": args.manifest_sha256,
            "links_sha256": pins.links_sha256,
            "gallery_sha256": pins.gallery_sha256,
            "inputs": list(evidence),
        },
    )
    print(pins.links_sha256)


if __name__ == "__main__":
    main()
