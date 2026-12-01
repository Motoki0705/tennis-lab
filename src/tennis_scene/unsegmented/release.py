"""Publish the pinned detector-window observations consumed by Auto analytics."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np

from src.tennis_scene.generate_dataset.manifest import (
    AUTO_WINDOW_RELEASE_SCHEMA,
    validate_id_component,
)
from src.tennis_scene.multiview_scene.inputs import INPUT_NODE, FrozenInputs
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    APPEARANCE_FEATURES_PORT,
    PersonAppearanceFeaturesOutput,
    require_alignment,
)
from src.tennis_scene.pipeline.components.people.player_identity_features import (
    CachedIdentityCamera,
    cached_clip_appearance,
)
from src.tennis_scene.pipeline.orchestration.clip_inputs import PreparedDatasetClip
from src.tennis_scene.pipeline.provenance.video_artifact import store_lock
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.tennis_scene.player_identity.descriptors import ClipAppearance
from src.tennis_scene.player_identity.export import write_pipeline_identity_outputs
from src.tennis_scene.player_identity.linking import ClipDescriptors, link_players
from src.tennis_scene.player_identity.linking_config import PlayerIdentityLinkingConfig
from src.tennis_scene.player_identity.sidecars import (
    IDENTITY_FEATURES_NODE,
    identity_feature_reference,
)
from src.tennis_scene.schema import SceneResult
from src.tennis_scene.unsegmented.ball import load_component
from src.tennis_scene.unsegmented.stage2 import STAGE2_LOCK, WindowInputs, window_court
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.checksum import dual_sha256
from src.utils.io import json_value, load_json, write_json_atomic


def _identity_features(
    inputs: WindowInputs,
    key: str,
    store: ClipStore,
    scene_ref: ArtifactRef,
    frozen: FrozenInputs,
) -> ClipDescriptors:
    scene = store.load(scene_ref, ArtifactCodec(SceneResult))
    ids, visibility = scene.player_track_ids, scene.human_kp_vis
    rows = frozen.people.source_rows
    source = frozen.people.raw
    if (
        ids is None
        or visibility is None
        or not np.array_equal(ids, frozen.people.grouped.identities)
        or visibility.shape[:3] != rows.shape
        or (visibility[rows < 0] != 0).any()
    ):
        raise ValueError(
            f"{key}: scene P-axis or visibility disagrees with tracked detector rows"
        )
    obs = StoreReader(inputs.root / "observations" / key / "scene.json")
    if dual_sha256(obs.index_path) != frozen.pins["legacy_index_sha256"]:
        raise ValueError(f"{key}: identity inputs changed since tracking")
    clip = next(clip for clip in inputs.clips if clip.inputs.record.clip_id == key)
    media = clip.media.source
    cameras = []
    provenance = {}
    for v, video in enumerate(media.videos):
        cam = video.camera_id
        det_node, feat_node = (
            f"person_detection/{cam}",
            f"person_appearance_features/{cam}",
        )
        det_ref, feat_ref = (
            frozen.pins["observations"][det_node],
            frozen.pins["appearance"][cam],
        )
        feature = read_component_descriptor(
            obs.root, feat_ref, node=feat_node, source_sha256=obs.source_sha256
        )
        if feature["dependencies"] != {"detections": det_ref}:
            raise ValueError(
                f"{key}/{cam}: identity features refer to a different detector generation"
            )
        detections = load_component(
            obs.root,
            det_node,
            media,
            det_ref,
            PersonDetectionOutput,
            "person_detections",
            2,
        )
        appearance = load_component(
            obs.root,
            feat_node,
            media,
            feat_ref,
            PersonAppearanceFeaturesOutput,
            APPEARANCE_FEATURES_PORT.schema,
            APPEARANCE_FEATURES_PORT.version,
        )
        detector_rows = require_alignment(video, detections, appearance)
        p, t = np.nonzero(rows[:, v] >= 0)
        offsets = rows[p, v, t]
        if (
            not np.array_equal(detector_rows[offsets], offsets)
            or (offsets < detections.frame_offsets[t]).any()
            or (offsets >= detections.frame_offsets[t + 1]).any()
            or len(np.unique(offsets)) != len(offsets)
        ):
            raise ValueError(
                f"{key}/{cam}: identity samples do not refer to unique original detector rows"
            )
        cameras.append(CachedIdentityCamera(video, detections, appearance, rows[:, v]))
        provenance[cam] = {det_node: det_ref, feat_node: feat_ref}
    if source.camera_ids != media.camera_ids:
        raise ValueError(
            f"{key}: tracked identity camera order differs from the exported media"
        )
    appearance = cached_clip_appearance(
        ids, visibility, tuple(cameras), sampling="tracked_detection_rows_spaced4_v1"
    )
    obs.assert_unchanged()
    publish_tracked_identity_features(store, scene_ref, appearance, provenance)
    start = load_json(clip.inputs.clip_dir / "clip.json")["global_start_sec"]
    return ClipDescriptors(key, start, appearance)


def publish_tracked_identity_features(
    store: ClipStore,
    scene_ref: ArtifactRef,
    appearance: ClipAppearance,
    observations: Mapping[str, Any],
) -> ArtifactRef:
    return store.publish(
        IDENTITY_FEATURES_NODE,
        appearance,
        ArtifactCodec(ClipAppearance),
        schema="clip_player_identity_features",
        version=1,
        dependencies={"scene": scene_ref},
        identity={
            "method": "tracked_detection_rows_spaced4_v1",
            "observations": observations,
            "feature_identity": appearance.feature_identity,
            "scene": json_value(scene_ref),
        },
        provenance={"origin": "component", "observations": observations},
    )


def _copy_pinned(source: Path, target: Path, pin: str | None = None) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    copyfile(source, target)
    digest: str = dual_sha256(target)
    if pin is not None and digest != pin:
        raise ValueError(f"Release file changed while copying: {source}")
    return digest


def _stage_clip(
    staging: Path,
    clip: PreparedDatasetClip,
    reader: StoreReader,
    sums: dict[str, str],
) -> tuple[dict[str, Any], tuple[str, object]]:
    key = clip.inputs.record.clip_id
    base = (
        Path("videos")
        / clip.inputs.record.video_id
        / "clips"
        / clip.inputs.record.clip_name
    )

    def stage(
        path: Path, relative: Path, expected: str | None = None
    ) -> dict[str, str]:
        name = relative.as_posix()
        sig = _copy_pinned(path, staging / relative, expected)
        sums[name] = sig
        return {"path": name, "sha256": sig}

    clip_json = stage(
        clip.inputs.clip_dir / "clip.json",
        base / "clip.json",
        clip.inputs.manifest_sha256,
    )
    cameras = [
        {
            **stage(
                video.path, base / "media" / f"{video.camera_id}.mp4", video.sha256
            ),
            "camera_id": video.camera_id,
            "fps": video.fps,
            "num_frames": video.num_frames,
        }
        for video in clip.media.source.videos
    ]
    features = identity_feature_reference(
        reader.root, reader.document, require_component_origin=True
    )
    for node, ref in reader.references.items():
        descriptor = reader.descriptor(node)
        relative = Path(ref["path"])
        stage(reader.root / relative, base / "scene" / relative, ref["sha256"])
        for name, array in descriptor["arrays"].items():
            if Path(name).name != name:
                raise ValueError(f"{key}: invalid component array path")
            item = relative.parent / name
            stage(reader.root / item, base / "scene" / item, array["sha256"])
    index = {
        **stage(reader.index_path, base / "scene" / "scene.json"),
        "source_sha256": reader.source_sha256,
        "revision": reader.document["revision"],
    }
    reader.assert_unchanged()
    return (
        {
            "clip_id": key,
            "fps": clip.media.source.fps,
            "frames": clip.media.source.num_frames,
            "clip_json": clip_json,
            "scene": index,
            "cameras": cameras,
        },
        (clip_json["sha256"], features),
    )


def _verify_existing(root: Path, identity: dict[str, Any]) -> tuple[str, str]:
    manifest = root / "manifest.json"
    if load_json(manifest)["provenance"] != identity:
        raise ValueError("Release already exists with different inputs")
    expected = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", maxsplit=1)
        path = (root / name).resolve()
        if not path.is_relative_to(root) or path in expected:
            raise ValueError("Invalid release checksum path")
        expected[path] = digest
    actual = {p for p in root.rglob("*") if p.is_file()} - {root / "SHA256SUMS"}
    if actual != expected.keys() or any(
        dual_sha256(p) != pin for p, pin in expected.items()
    ):
        raise ValueError("Existing release files differ from their checksums")
    return expected[manifest], expected[
        root / "identity" / "player_identity_links.json"
    ]


def publish_release(
    dataset: Path, video_id: str, output: Path, release_name: str
) -> None:
    began = perf_counter()
    validate_id_component(release_name, field_name="release name")
    output, dataset = output.resolve(), dataset.resolve()
    if output.is_relative_to(dataset) or dataset.is_relative_to(output):
        raise ValueError(
            "Window media dataset and reconstruction output must be separate"
        )
    with store_lock(output, STAGE2_LOCK):
        inputs = WindowInputs.open(dataset, video_id, output)
        bodies, body_pin = inputs.receipt("body")
        tracked, tracks_pin = inputs.receipt("tracks")
        window_court(inputs)
        if (
            bodies["clips"].keys() != inputs.clip_ids
            or tracked["clips"].keys() != inputs.clip_ids
        ):
            raise ValueError(
                "Release requires complete body recovery on the current tracked windows"
            )
        clips = _release_clip_inputs(inputs, tracked, bodies)
        root = inputs.root / "releases"
        destination = root / release_name
        identity = {
            "dataset_sha256": inputs.dataset_sha256,
            "inputs_sha256": inputs.inputs_sha256,
            "tracks_sha256": tracks_pin,
            "body_sha256": body_pin,
            "release_name": release_name,
        }
        with store_lock(root, ".release.lock"):
            if destination.exists():
                manifest_pin, links_pin = _verify_existing(destination, identity)
            else:
                manifest_pin, links_pin = _publish(
                    inputs, tracked, clips, destination, identity
                )
            inputs.complete(
                "release",
                began,
                manifest_sha256=manifest_pin,
                identity_links_sha256=links_pin,
                release_name=release_name,
                upstream_sha256=body_pin,
            )


def _release_clip_inputs(
    inputs: WindowInputs, tracked: dict[str, Any], bodies: dict[str, Any]
) -> dict[str, tuple[ClipStore, ArtifactRef, ArtifactRef]]:
    result = {}
    for clip in inputs.clips:
        source = clip.media.source
        key = source.clip_id
        store = ClipStore(
            inputs.root / "scenes" / key, json_value(source), memory_entries=0
        )
        scene_ref = ArtifactRef(**bodies["clips"][key]["scene"])
        row = tracked["clips"][key]
        ref = ArtifactRef(**row["reference"])
        index = inputs.root / "observations" / key / "scene.json"
        if (
            store.active("scene_assembly") != scene_ref
            or store.active(INPUT_NODE) != ref
            or dual_sha256(index) != row["pins"]["legacy_index_sha256"]
        ):
            raise ValueError(f"{key}: active scene, tracking or observations changed")
        result[key] = (store, scene_ref, ref)
    return result


def _publish(
    inputs: WindowInputs,
    tracked: dict[str, Any],
    clips: dict[str, tuple[ClipStore, ArtifactRef, ArtifactRef]],
    destination: Path,
    identity: dict[str, Any],
) -> tuple[str, str]:
    records, descriptors, bindings = [], [], {}
    sums: dict[str, str] = {}
    sides = {row["pins"]["players_per_side"] for row in tracked["clips"].values()}
    if len(sides) != 1:
        raise ValueError("Stage 2 release requires one declared roster size")
    with TemporaryDirectory(dir=destination.parent, prefix=".publishing-") as temp:
        staging = Path(temp)
        for clip in inputs.clips:
            key = clip.media.source.clip_id
            store, scene_ref, ref = clips[key]
            frozen = store.load(ref, ArtifactCodec(FrozenInputs))
            descriptors.append(
                _identity_features(inputs, key, store, scene_ref, frozen)
            )
            reader = StoreReader(store.root / "scene.json")
            if reader.references["scene_assembly"] != json_value(scene_ref):
                raise ValueError(f"{key}: scene changed before staging")
            row, binding = _stage_clip(staging, clip, reader, sums)
            bindings[key] = binding
            records.append(row)
            clip.inputs.snapshot.assert_unchanged()
        config = PlayerIdentityLinkingConfig.preset("match_default")
        linked = link_players(
            descriptors,
            config,
            identity_scope=f"{inputs.dataset_id}/{inputs.video_id}",
            warmup_roster_size=2 * sides.pop(),
        )
        hashes = write_pipeline_identity_outputs(
            staging / "identity", linked, config, inputs=bindings
        )
        manifest_pin = _write_release_manifest(
            staging, f"{inputs.dataset_id}/{destination.name}", records, identity, sums
        )
        inputs.assert_unchanged()
        staging.rename(destination)
    return manifest_pin, hashes.links_sha256


def _write_release_manifest(
    staging: Path,
    benchmark_id: str,
    records: list[dict[str, Any]],
    identity: dict[str, Any],
    sums: dict[str, str],
) -> str:
    for path in (staging / "identity").iterdir():
        sums[path.relative_to(staging).as_posix()] = dual_sha256(path)
    manifest = staging / "manifest.json"
    write_json_atomic(
        manifest,
        {
            "schema": AUTO_WINDOW_RELEASE_SCHEMA,
            "benchmark_id": benchmark_id,
            "scene_schema_version": 2,
            "clips": records,
            "totals": {"clips": len(records)},
            "provenance": identity,
        },
    )
    manifest_pin: str = dual_sha256(manifest)
    sums["manifest.json"] = manifest_pin
    (staging / "SHA256SUMS").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in sorted(sums.items()))
    )
    return manifest_pin
