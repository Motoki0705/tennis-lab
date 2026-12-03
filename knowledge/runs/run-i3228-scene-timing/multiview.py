"""Measure the multiview CPU stages with pinned observations and body parameters."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from run import (
    CONDITION,
    REFERENCE,
    REPO,
    artifact,
    compare_saved,
    cpu_only,
    cpu_placement,
    head,
    process_component,
    read_json,
    runtime,
    snapshot,
    source_of,
    timed,
)

from src.tennis_scene.multiview_pose.inputs import PinnedCourtSide, read_saved_inputs
from src.tennis_scene.multiview_pose.reconstruct import DEFAULT_CONFIG, reconstruct
from src.tennis_scene.multiview_pose.storage import publish_candidates
from src.tennis_scene.multiview_scene.configuration import MultiviewSceneConfig
from src.tennis_scene.multiview_scene.inputs import FrozenInputs, assemble_players
from src.tennis_scene.multiview_scene.recipe import (
    INPUT_NODE,
    PlacementInputs,
    SceneInputs,
    TrackedScene,
    adapter_settings,
    make_clip_execution,
    prepare_store,
)
from src.tennis_scene.multiview_tracking.schema import TrackingConfig
from src.tennis_scene.multiview_tracking.storage import (
    read_candidate_store,
    read_tracks,
    track_store,
)
from src.tennis_scene.pipeline.components.body.body_placement import BodyPlacementModule
from src.tennis_scene.pipeline.components.body.gvhmr import GVHMROutput
from src.tennis_scene.pipeline.contracts import AssemblyContext
from src.tennis_scene.pipeline.runtime.runner import ExecutionPlan, PlanExecutor
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_export import export_scene
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.io import json_value, write_json_atomic

COURT_SIDE_DIGEST = "a5f987bd59d40a2f20d19d7802a4435748f9e23fb61cddc0bc3a7b704d4cd668"
COURT_SIDE_STORE = (
    REPO / "knowledge/runs/run-court-side-video-shared-20261118/side-store"
)


def pinned_body(root: Path, clip: str, place_record: dict[str, Any]) -> StoreReader:
    body = StoreReader(root / "bodies" / clip / "scene.json")
    pins = place_record["clips"][clip]["components"]
    for key, old in pins.items():
        current = body.references[key]
        if any(
            current[field] != old[field]
            for field in ("artifact_id", "execution_key", "sha256")
        ):
            raise ValueError(f"#3113 body reference changed: {clip}/{key}")
    return body


def save_result(
    row: dict[str, Any],
    store: ClipStore,
    reference: StoreReader,
    component: Any,
    value: Any,
) -> ArtifactRef:
    node = component.io.name
    ref = timed(
        row,
        "store_publish",
        store.publish,
        node,
        value,
        ArtifactCodec(component.io.output_type),
        schema=component.io.output_schema,
        version=component.io.version,
        identity={"replay": CONDITION["main_commit"], "node": node},
        dependencies={},
        provenance={"origin": "cpu_replay"},
    )
    row["output_ref"] = json_value(ref)
    row["parity"] = compare_saved(reference, node, store.descriptor(ref))
    return ref


def measure_clip(
    args: argparse.Namespace,
    clip: str,
    config: MultiviewSceneConfig,
    place: dict[str, Any],
    side: PinnedCourtSide,
) -> None:
    player, legacy = snapshot(args.i2363, clip)
    source = source_of(player)
    if len(source.videos) != 4 or source.clip_id != clip:
        raise ValueError(f"Unexpected multiview source: {clip}")
    target = args.output / clip
    target.mkdir(parents=True)
    timing: dict[str, Any] = {}
    observations = timed(timing, "pose_load", read_saved_inputs, legacy.root, side)
    if observations.observations.source != source:
        raise ValueError(f"Saved multiview observations differ: {clip}")

    pose_archive = args.candidates / clip
    poses = timed(
        timing, "pose_compute", reconstruct, observations.observations, DEFAULT_CONFIG
    )
    pose_ref = timed(
        timing,
        "pose_publish",
        publish_candidates,
        target / "candidates",
        legacy.root,
        observations,
        poses,
        DEFAULT_CONFIG,
    )
    generated_pose = StoreReader(target / "candidates/scene.json")
    old_pose = StoreReader(pose_archive / "scene.json")
    timing["pose_parity"] = compare_saved(
        old_pose, "multiview_pose", generated_pose.descriptor("multiview_pose")
    )
    timing["pose_ref"] = json_value(pose_ref)

    track_archive = args.v6_work / "tracking" / clip
    saved_track = StoreReader(track_archive / "scene.json")
    expected_track = place["clips"][clip]["track"]
    if (
        saved_track.references["multiview_tracking"]["sha256"]
        != expected_track["sha256"]
    ):
        raise ValueError(f"#3113 track reference changed: {clip}")
    track_desc = saved_track.descriptor("multiview_tracking")
    expected_pose = track_desc["provenance"]["frame_pose_candidates"]["artifact_id"]
    track = timed(
        timing,
        "tracking",
        track_store,
        pose_archive,
        target / "tracks",
        TrackingConfig(players_per_side=2),
        expected_artifact_id=expected_pose,
        observations=legacy.root,
    )
    new_track = StoreReader(target / "tracks/scene.json")
    timing["track_ref"] = json_value(track)
    timing["track_parity"] = compare_saved(
        saved_track, "multiview_tracking", new_track.descriptor("multiview_tracking")
    )

    body = pinned_body(args.v6_work, clip, place)
    if body.source_sha256 != player.source_sha256:
        raise ValueError(f"#3113 body source differs: {clip}")
    frozen = timed(
        timing,
        "prepare_load_frozen",
        artifact,
        body,
        INPUT_NODE,
        INPUT_NODE,
        1,
        FrozenInputs,
    )
    saved_tracks = timed(
        timing,
        "prepare_load_tracks",
        read_tracks,
        track_archive,
        expected_artifact_id=expected_track["artifact_id"],
    )
    _, _, saved_poses = timed(
        timing,
        "prepare_load_candidates",
        read_candidate_store,
        pose_archive,
        expected_artifact_id=expected_pose,
    )
    people = timed(
        timing,
        "prepare_assemble_players",
        assemble_players,
        source,
        saved_tracks,
        saved_poses,
        observations.observations.detections,
        observations.observations.poses,
        players_per_side=2,
        threshold=config.human_vis_threshold,
        crops=config.crops,
    )
    prepared_inputs = replace(frozen, people=people)
    prepared = timed(
        timing,
        "prepare_publish",
        prepare_store,
        target / "prepare",
        source,
        prepared_inputs,
        legacy.index_path,
        adapter_settings(config, CONDITION["main_commit"]),
    )
    plan = make_clip_execution(
        prepared, config, CONDITION["main_commit"], prepare_only=True
    )
    executor = PlanExecutor(ExecutionPlan([plan]))
    timed(timing, "prepare_execute", executor.run)
    prepared_index = StoreReader(prepared.store.index_path)
    for key in (INPUT_NODE, "body_view_selection"):
        timing[f"prepare_parity_{key}"] = compare_saved(
            body, key, prepared_index.descriptor(key)
        )

    context = AssemblyContext(source)
    recovered = timed(
        timing,
        "placement_load_gvhmr",
        artifact,
        body,
        "gvhmr",
        "body_parameters",
        2,
        GVHMROutput,
    )
    placed_inputs = timed(
        timing,
        "placement_assemble",
        PlacementInputs().assemble,
        context,
        {"tracked": frozen, "recovered": recovered},
    )
    component = cpu_placement(
        BodyPlacementModule(
            source.camera_ids,
            config.people,
            config.player_placement,
            reprojection_px=config.player_reprojection_px,
        )
    )
    placed = timed(
        timing, "placement_compute", process_component, component, placed_inputs
    )
    destination = ClipStore(target / "body", json_value(source), memory_entries=0)
    placement_storage: dict[str, Any] = {}
    save_result(placement_storage, destination, body, component, placed)
    timing["placement_storage"] = placement_storage

    scene = TrackedScene(
        source,
        ArtifactRef(**body.references[INPUT_NODE]),
        frozen.pins,
        frozen.people.sides,
    )
    scene_inputs = timed(
        timing,
        "scene_assemble_inputs",
        SceneInputs().assemble,
        context,
        {"tracked": frozen, "placement": placed},
    )
    assembled = timed(timing, "scene_compute", scene.process, scene_inputs)
    scene_storage: dict[str, Any] = {}
    scene_ref = save_result(scene_storage, destination, body, scene, assembled)
    timing["scene_storage"] = scene_storage
    timed(
        timing,
        "scene_export",
        export_scene,
        destination,
        assembled,
        scene_ref,
        node="scene_assembly",
    )
    write_json_atomic(target / "timing.json", timing)
    print(f"{clip}: {timing['placement_compute']['wall_s']:.3f}s S1", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("i2363", "v6-work", "candidates", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--clip", action="append", choices=CONDITION["clips"])
    args = parser.parse_args()
    for field in ("i2363", "v6_work", "candidates", "output"):
        setattr(args, field, getattr(args, field).resolve())
    if not args.output.is_relative_to((REPO / "outputs").resolve()) or any(
        args.output.is_relative_to(path)
        for path in (args.i2363, args.v6_work, args.candidates)
    ):
        parser.error("Use a dedicated scratch output separate from archived inputs")
    with cpu_only():
        revision = head()
        args.output.mkdir(parents=True)
        _, yaml = runtime(args.i2363, args.output)
        config = MultiviewSceneConfig.from_batch_yaml(yaml)
        place = read_json(args.v6_work / "place.json")
        if any(
            place["placement"][key] != value
            for key, value in CONDITION["placement"].items()
        ):
            raise ValueError("The bodies must use the locked S1+B0 placement")
        side = PinnedCourtSide.load(
            COURT_SIDE_STORE,
            COURT_SIDE_DIGEST,
            args.i2363 / "court",
            args.i2363 / "court-drift",
        )
        clips = args.clip or sorted(CONDITION["clips"])
        for clip in clips:
            measure_clip(args, clip, config, place, side)
        write_json_atomic(
            args.output / "done.json",
            {
                "head": revision,
                "main_commit": CONDITION["main_commit"],
                "cuda_visible_devices": "",
                "cuda_initialized": torch.cuda.is_initialized(),
                "threads": CONDITION["threads"],
                "clips": clips,
                "court_side_digest": COURT_SIDE_DIGEST,
                "court_digest": REFERENCE["court_digest"],
            },
        )


if __name__ == "__main__":
    main()
